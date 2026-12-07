"""Compare multiclass models for LG Aimers 2 and export review artifacts."""
import argparse
import json
from pathlib import Path
import re

from catboost import CatBoostClassifier, CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from reference_models import compare_line_specialist, fit_baseline

SEED = 42
LABELS = (0, 1, 2)
ID = "PRODUCT_ID"
TARGET = "Y_Class"
QUALITY = "Y_Quality"
GROUPS = ["LINE", "PRODUCT_CODE"]
TIMESTAMP = "TIMESTAMP"
QUALITY_PREDICTION = "estimated_quality"
PHASE_COLUMNS = {"236055": 2875, "236080": 3326}


def make_demo(phase):
    """Generate independent synthetic runs with imbalanced classes and missing values."""
    rng = np.random.default_rng(SEED + int(phase))
    rows = 660
    values = rng.normal(size=(rows, 24))
    lines = rng.integers(0, 3, rows)
    products = rng.integers(0, 3, rows)
    quality = (
        1.4 * values[:, 0] - 0.8 * values[:, 1] + 0.5 * values[:, 2] * values[:, 3]
        + 0.45 * lines - 0.55 * products + rng.normal(0, 0.3, rows)
    )
    target = np.select([quality < -1.55, quality > 1.55], [0, 2], default=1)
    values[rng.random(values.shape) < 0.045] = np.nan
    frame = pd.DataFrame(values, columns=[f"X_{i}" for i in range(1, 25)])
    frame[ID] = [f"DEMO-{i + 1:04d}" for i in range(rows)]
    frame["LINE"] = [f"DEMO-L{i + 1}" for i in lines]
    frame["PRODUCT_CODE"] = [f"DEMO-P{i + 1}" for i in products]
    if phase == "236055":
        frame[TIMESTAMP] = pd.date_range("2026-01-01", periods=rows, freq="h")
    frame[TARGET] = target
    frame[QUALITY] = quality
    return frame.iloc[:540].copy(), frame.iloc[540:].drop(columns=[TARGET, QUALITY]).copy()


def load_data(phase, path):
    if path is None:
        return make_demo(phase)
    return tuple(pd.read_csv(path / name, dtype={ID: "string"}) for name in ("train.csv", "test.csv"))


def features(train, test, phase, demo):
    process = sorted(
        (name for name in train if re.fullmatch(r"X_[1-9]\d*", name)),
        key=lambda name: int(name[2:]),
    )
    expected = set(f"X_{i}" for i in range(1, PHASE_COLUMNS[phase] + 1))
    if not demo and (
        set(process) != expected
        or {name for name in test if re.fullmatch(r"X_[1-9]\d*", name)} != expected
    ):
        raise ValueError(f"{phase} requires {PHASE_COLUMNS[phase]} process columns in both files")
    if {TARGET, QUALITY} & set(test):
        raise ValueError("test.csv must omit both quality targets")
    model_inputs = GROUPS + process
    source_columns = [ID, *model_inputs]
    if phase == "236055":
        source_columns.append(TIMESTAMP)

    matrices = []
    for source, required in ((train, [*source_columns, TARGET, QUALITY]), (test, source_columns)):
        missing = set(required) - set(source)
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing)[:12])}")
        if source.empty or source[ID].isna().any() or not source[ID].is_unique:
            raise ValueError("Input files must contain rows with unique, non-empty PRODUCT_ID values")
        matrix = source[model_inputs].copy()
        for name in GROUPS:
            matrix[name] = matrix[name].astype("string").fillna("(missing)").astype(str)
        numeric = matrix[process].apply(pd.to_numeric, errors="raise")
        matrix = pd.concat([matrix[GROUPS], numeric.replace([np.inf, -np.inf], np.nan)], axis=1)
        if phase == "236055":
            timestamp = pd.to_datetime(source[TIMESTAMP], errors="coerce", format="mixed")
            if timestamp.isna().any():
                raise ValueError("Missing or invalid TIMESTAMP in online-stage input")
            matrix["process_hour"] = timestamp.dt.hour
            matrix["process_weekday"] = timestamp.dt.dayofweek
        matrices.append(matrix)
    if set(train[ID]) & set(test[ID]):
        raise ValueError("Train and test PRODUCT_ID values overlap")
    return matrices


def make_estimator(estimator, iterations, cat_features=GROUPS):
    return estimator(
        iterations=iterations, depth=6, learning_rate=0.08,
        cat_features=cat_features, random_seed=SEED, verbose=False,
        allow_writing_files=False, thread_count=2, one_hot_max_size=16, border_count=32,
    )


def fit_stack(x, y, quality, iterations):
    """Each training row gets a quality estimate from a regressor that never saw that row."""
    fold_count = min(5, int(y.value_counts().min()))
    if fold_count < 2:
        raise ValueError("At least two rows per class are needed for out-of-fold stacking")
    folds = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=SEED)
    estimated = np.full(len(x), np.nan)
    for fit_idx, pred_idx in folds.split(x, y):
        regressor = make_estimator(CatBoostRegressor, iterations)
        regressor.fit(x.iloc[fit_idx], quality.iloc[fit_idx])
        estimated[pred_idx] = regressor.predict(x.iloc[pred_idx], thread_count=2)
    if not np.isfinite(estimated).all():
        raise ValueError("Missing or invalid out-of-fold quality predictions")
    classifier = make_estimator(CatBoostClassifier, iterations)
    classifier.fit(x.assign(**{QUALITY_PREDICTION: estimated}), y)

    regressor = make_estimator(CatBoostRegressor, iterations)
    regressor.fit(x, quality)
    return classifier, regressor


def predict_stack(model, x):
    classifier, regressor = model
    return classifier.predict_proba(
        x.assign(**{QUALITY_PREDICTION: regressor.predict(x, thread_count=2)}), thread_count=2
    )


def predicted_labels(probabilities):
    return np.asarray(LABELS)[probabilities.argmax(axis=1)]


def metrics(y, predictions):
    by_class = y.value_counts()
    return {
        "rows": len(y),
        "macro_f1": float(f1_score(y, predictions, labels=LABELS, average="macro", zero_division=0)),
        "recall_by_class": dict(zip(map(str, LABELS), recall_score(
            y, predictions, labels=LABELS, average=None, zero_division=0
        ).tolist())),
        "support_by_class": {str(label): int(by_class.get(label, 0)) for label in LABELS},
        "confusion_matrix": confusion_matrix(y, predictions, labels=LABELS).tolist(),
    }


def run(args):
    demo = args.data_dir is None
    train, test = load_data(args.phase, args.data_dir)
    x, x_test = features(train, test, args.phase, demo)
    y = pd.to_numeric(train[TARGET], errors="raise")
    if set(y) != set(LABELS) or y.value_counts().min() < 3:
        raise ValueError("Y_Class must contain at least three examples of each label (0, 1, 2)")
    y = y.astype(int)
    quality = pd.to_numeric(train[QUALITY], errors="raise")
    if not np.isfinite(quality).all():
        raise ValueError("Y_Quality must contain finite values for regression stacking")
    fit_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=SEED, stratify=y
    )
    x_fit, x_val = x.iloc[fit_idx], x.iloc[val_idx]
    y_fit, y_val = y.iloc[fit_idx], y.iloc[val_idx]
    if set(y_fit) != set(LABELS) or set(y_val) != set(LABELS):
        raise ValueError("Split requires all classes in train and validation")

    direct = make_estimator(CatBoostClassifier, args.iterations)
    direct.fit(x_fit, y_fit)
    stack = fit_stack(x_fit, y_fit, quality.iloc[fit_idx], args.iterations)
    baseline = fit_baseline(x_fit, y_fit, args.phase)
    validation = {
        "baseline": predicted_labels(baseline.predict_proba(x_val)),
        "direct": predicted_labels(direct.predict_proba(x_val, thread_count=2)),
        "stack": predicted_labels(predict_stack(stack, x_val)),
    }
    report = {
        "dataset": "synthetic_demo" if demo else "dacon_local",
        "phase": args.phase,
        "seed": SEED,
        "split": "stratified random holdout, 25% validation",
        "prediction_model": args.model,
        "data_profile": {
            "train_rows": len(train),
            "test_rows": len(test),
            "process_variables": sum(name.startswith("X_") for name in x),
            "train_class_count": {str(label): int((y == label).sum()) for label in LABELS},
        },
        "models": {name: metrics(y_val, labels) for name, labels in validation.items()},
        "groups": [],
    }
    if args.compare_hybrid:
        threshold, hybrid, details = compare_line_specialist(
            x_fit, y_fit, quality.iloc[fit_idx], x_val,
            make_estimator(CatBoostRegressor, args.iterations),
            make_estimator(CatBoostClassifier, args.iterations, cat_features=[]),
        )
        comparison = {"quality_threshold": threshold, "line_hybrid": hybrid}
        report["models"].update({name: metrics(y_val, labels) for name, labels in comparison.items()})
        details["validation_by_line"] = {}
        for line in details["lines"]:
            positions = np.flatnonzero(x_val["LINE"].eq(line).to_numpy())
            if positions.size:
                details["validation_by_line"][line] = {
                    name: metrics(y_val.iloc[positions], labels[positions])
                    for name, labels in comparison.items()
                }
        report["line_specialist"] = details

    for group in GROUPS:
        for value, positions in x_val.groupby(group, sort=True).indices.items():
            group_metrics = metrics(y_val.iloc[positions], validation[args.model][positions])
            report["groups"].append({"field": group, "value": str(value), **group_metrics})

    if args.model == "baseline":
        probabilities = fit_baseline(x, y, args.phase).predict_proba(x_test)
    elif args.model == "direct":
        direct.fit(x, y)
        probabilities = direct.predict_proba(x_test, thread_count=2)
    else:
        probabilities = predict_stack(fit_stack(x, y, quality, args.iterations), x_test)
    predictions = test[[ID, *GROUPS]].copy()
    predictions[TARGET] = predicted_labels(probabilities)
    for label in LABELS:
        predictions[f"p_{label}"] = probabilities[:, label]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    predictions.to_csv(args.out / "predictions.csv", index=False)
    predictions[[ID, TARGET]].to_csv(args.out / "submission.csv", index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=list(PHASE_COLUMNS))
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--demo", action="store_true")
    data.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=["baseline", "direct", "stack"], default="direct")
    parser.add_argument("--compare-hybrid", action="store_true", help="Compare online line-specific models")
    parser.add_argument("--iterations", type=int, help="Defaults to 20 in demo mode and 160 with local data")
    args = parser.parse_args()
    if args.compare_hybrid and (args.phase != "236055" or args.demo):
        parser.error("--compare-hybrid requires local online-stage data (--phase 236055 --data-dir)")
    if args.iterations is None:
        args.iterations = 20 if args.demo else 160
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    report = run(args)
    for name, result in report["models"].items():
        print(f"{report['dataset']} {args.phase} {name}: Macro-F1 {result['macro_f1']:.4f}")
    print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()
