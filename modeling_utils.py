"""Shared data checks, validation metrics and outputs for the modeling notebooks."""
import json
import re

from catboost import CatBoostClassifier, CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split

SEED = 42
LABELS = (0, 1, 2)
ID = "PRODUCT_ID"
TARGET = "Y_Class"
QUALITY = "Y_Quality"
GROUPS = ["LINE", "PRODUCT_CODE"]
TIMESTAMP = "TIMESTAMP"
QUALITY_PREDICTION = "estimated_quality"
PHASE_COLUMNS = {"236055": 2875, "236080": 3326}
VALIDATION_FRACTION = 0.25


def features(train, test, phase, *, use_time=True):
    process = sorted(
        (name for name in train if re.fullmatch(r"X_[1-9]\d*", name)),
        key=lambda name: int(name[2:]),
    )
    expected = set(f"X_{i}" for i in range(1, PHASE_COLUMNS[phase] + 1))
    if (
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
        if phase == "236055" and use_time:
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


def out_of_fold_quality(x, y, quality, iterations):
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
    return estimated


def fit_stack(x, y, quality, iterations):
    estimated = out_of_fold_quality(x, y, quality, iterations)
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


def class_target(train):
    labels = pd.to_numeric(train[TARGET], errors="raise")
    if set(labels) != set(LABELS) or labels.value_counts().min() < 3:
        raise ValueError("Y_Class must contain at least three examples of each label (0, 1, 2)")
    return labels.astype(int)


def quality_target(train):
    quality = pd.to_numeric(train[QUALITY], errors="raise")
    if not np.isfinite(quality).all():
        raise ValueError("Y_Quality must contain finite values")
    return quality


def validation_indices(y):
    fit_indices, validation_indices = train_test_split(
        np.arange(len(y)), test_size=VALIDATION_FRACTION, random_state=SEED, stratify=y
    )
    if set(y.iloc[fit_indices]) != set(LABELS) or set(y.iloc[validation_indices]) != set(LABELS):
        raise ValueError("Split requires all classes in train and validation")
    return fit_indices, validation_indices


def validation_report(phase, train, test, x_val, y_val, comparisons, model_name):
    """Package model and line/product metrics for JSON export and Agent review."""
    train_classes = pd.to_numeric(train[TARGET], errors="raise")
    groups = []
    for field in GROUPS:
        for value, positions in x_val.groupby(field, sort=True).indices.items():
            statistics = metrics(y_val.iloc[positions], comparisons[model_name][positions])
            groups.append({"field": field, "value": str(value), **statistics})
    return {
        "dataset": "dacon_local",
        "phase": phase,
        "seed": SEED,
        "split": "stratified random holdout, 25% validation",
        "prediction_model": model_name,
        "data_profile": {
            "train_rows": len(train),
            "test_rows": len(test),
            "process_variables": PHASE_COLUMNS[phase],
            "train_class_count": {
                str(label): int((train_classes == label).sum()) for label in LABELS
            },
        },
        "models": {name: metrics(y_val, labels) for name, labels in comparisons.items()},
        "groups": groups,
    }


def save_submission(test, labels, sample_path, output_dir):
    submission = test[[ID]].copy()
    submission[TARGET] = labels
    if sample_path.is_file():
        sample = pd.read_csv(sample_path, dtype={ID: "string"})
        if not {ID, TARGET}.issubset(sample.columns):
            raise ValueError("sample_submission.csv requires PRODUCT_ID and Y_Class columns")
        sample_ids = sample[ID]
        if sample_ids.isna().any() or not sample_ids.is_unique or set(sample_ids) != set(test[ID]):
            raise ValueError("sample_submission.csv and test.csv must contain the same unique PRODUCT_ID values")
        submission = submission.set_index(ID).loc[sample_ids].reset_index()
    output_dir.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_dir / "submission.csv", index=False)


def save_validation(report, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def save_scores(test, probabilities, output_dir):
    scores = test[[ID, *GROUPS]].copy()
    scores[TARGET] = predicted_labels(probabilities)
    for label in LABELS:
        scores[f"p_{label}"] = probabilities[:, label]
    output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_dir / "predictions.csv", index=False)
