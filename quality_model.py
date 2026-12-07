"""LG Aimers 2기 품질 분류 실험. 설정을 확인한 뒤 위에서부터 실행합니다."""

# %% 1. Import
import json
import re
from pathlib import Path

from catboost import CatBoostClassifier, CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from reference_models import compare_line_specialist, fit_baseline

# %% 2. 실험 설정
PHASE = "236055"  # 온라인 예선 236055 / 오프라인 본선 236080
DATA_DIR = Path("data") / PHASE
OUTPUT_DIR = Path("runs") / PHASE
SUBMISSION_MODEL = "baseline"  # baseline / direct / stack
COMPARE_HYBRID = False  # 예선에서 라인 특화 모델도 비교하려면 True
ITERATIONS = 160
SEED = 42

LABELS = (0, 1, 2)
ID = "PRODUCT_ID"
TARGET = "Y_Class"
QUALITY = "Y_Quality"
GROUPS = ["LINE", "PRODUCT_CODE"]
TIMESTAMP = "TIMESTAMP"
QUALITY_PREDICTION = "estimated_quality"
PHASE_COLUMNS = {"236055": 2875, "236080": 3326}

if PHASE not in PHASE_COLUMNS:
    raise ValueError("PHASE는 '236055' 또는 '236080'이어야 합니다.")
if SUBMISSION_MODEL not in ("baseline", "direct", "stack"):
    raise ValueError("SUBMISSION_MODEL은 baseline, direct, stack 중 하나여야 합니다.")
if COMPARE_HYBRID and PHASE != "236055":
    raise ValueError("라인 특화 모델 비교는 온라인 예선에서만 사용할 수 있습니다.")
if ITERATIONS < 1:
    raise ValueError("ITERATIONS는 1 이상이어야 합니다.")

# %% 3. 전처리와 평가에 사용하는 함수
def features(train, test, phase):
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


# %% 4. Data Load
train = pd.read_csv(DATA_DIR / "train.csv", dtype={ID: "string"})
test = pd.read_csv(DATA_DIR / "test.csv", dtype={ID: "string"})
print(f"Train: {train.shape} | Test: {test.shape}")

# %% 5. Data Pre-processing
x, x_test = features(train, test, PHASE)
y = pd.to_numeric(train[TARGET], errors="raise")
if set(y) != set(LABELS) or y.value_counts().min() < 3:
    raise ValueError("Y_Class must contain at least three examples of each label (0, 1, 2)")
y = y.astype(int)
quality = pd.to_numeric(train[QUALITY], errors="raise")
if not np.isfinite(quality).all():
    raise ValueError("Y_Quality must contain finite values for regression stacking")
print(y.value_counts().sort_index().rename("Train class count"))

# %% 6. Train / Validation Split
fit_idx, val_idx = train_test_split(
    np.arange(len(y)), test_size=0.25, random_state=SEED, stratify=y
)
x_fit, x_val = x.iloc[fit_idx], x.iloc[val_idx]
y_fit, y_val = y.iloc[fit_idx], y.iloc[val_idx]
quality_fit = quality.iloc[fit_idx]
if set(y_fit) != set(LABELS) or set(y_val) != set(LABELS):
    raise ValueError("Split requires all classes in train and validation")

# %% 7. Baseline | 예선 RandomForest, 본선 Decision Tree
baseline = fit_baseline(x_fit, y_fit, PHASE)
baseline_labels = predicted_labels(baseline.predict_proba(x_val))

# %% 8. CatBoost 직접 분류
direct = make_estimator(CatBoostClassifier, ITERATIONS)
direct.fit(x_fit, y_fit)
direct_labels = predicted_labels(direct.predict_proba(x_val, thread_count=2))

# %% 9. 회귀 → 분류 스태킹
stack = fit_stack(x_fit, y_fit, quality_fit, ITERATIONS)
stack_labels = predicted_labels(predict_stack(stack, x_val))

# %% 10. Validation | Macro-F1, 클래스별 Recall, 혼동행렬
validation_labels = {"baseline": baseline_labels, "direct": direct_labels, "stack": stack_labels}
report = {
    "dataset": "dacon_local",
    "phase": PHASE,
    "seed": SEED,
    "split": "stratified random holdout, 25% validation",
    "prediction_model": SUBMISSION_MODEL,
    "data_profile": {
        "train_rows": len(train),
        "test_rows": len(test),
        "process_variables": PHASE_COLUMNS[PHASE],
        "train_class_count": {str(label): int((y == label).sum()) for label in LABELS},
    },
    "models": {name: metrics(y_val, labels) for name, labels in validation_labels.items()},
    "groups": [],
}

for group in GROUPS:
    for value, positions in x_val.groupby(group, sort=True).indices.items():
        group_metrics = metrics(y_val.iloc[positions], validation_labels[SUBMISSION_MODEL][positions])
        report["groups"].append({"field": group, "value": str(value), **group_metrics})

# %% 11. 예선 추가 실험 | 전체 회귀와 두 라인 특화 모델 비교
if COMPARE_HYBRID:
    threshold_labels, hybrid_labels, details = compare_line_specialist(
        x_fit, y_fit, quality_fit, x_val,
        make_estimator(CatBoostRegressor, ITERATIONS),
        make_estimator(CatBoostClassifier, ITERATIONS, cat_features=[]),
    )
    comparison = {"quality_threshold": threshold_labels, "line_hybrid": hybrid_labels}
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

validation_summary = pd.DataFrame({
    name: {"Macro-F1": result["macro_f1"], **{
        f"Recall {label}": value for label, value in result["recall_by_class"].items()
    }}
    for name, result in report["models"].items()
}).T
print(validation_summary.round(4))

# %% 12. Inference | 선택한 모델을 전체 학습 데이터로 다시 학습
if SUBMISSION_MODEL == "baseline":
    baseline = fit_baseline(x, y, PHASE)
    probabilities = baseline.predict_proba(x_test)
elif SUBMISSION_MODEL == "direct":
    direct.fit(x, y)
    probabilities = direct.predict_proba(x_test, thread_count=2)
else:
    stack = fit_stack(x, y, quality, ITERATIONS)
    probabilities = predict_stack(stack, x_test)

predictions = test[[ID, *GROUPS]].copy()
predictions[TARGET] = predicted_labels(probabilities)
for label in LABELS:
    predictions[f"p_{label}"] = probabilities[:, label]

# %% 13. Submit | 제출용 CSV와 Agent 입력 저장
submission = predictions[[ID, TARGET]]
sample_path = DATA_DIR / "sample_submission.csv"
if sample_path.is_file():
    sample = pd.read_csv(sample_path, dtype={ID: "string"})
    if not {ID, TARGET}.issubset(sample.columns):
        raise ValueError("sample_submission.csv requires PRODUCT_ID and Y_Class columns")
    sample_ids = sample[ID]
    if sample_ids.isna().any() or not sample_ids.is_unique or set(sample_ids) != set(test[ID]):
        raise ValueError("sample_submission.csv and test.csv must contain the same unique PRODUCT_ID values")
    # 제출 양식과 테스트 데이터의 순서가 달라도 제품 ID를 기준으로 맞춥니다.
    submission = submission.set_index(ID).loc[sample_ids].reset_index()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
submission.to_csv(OUTPUT_DIR / "submission.csv", index=False)
predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False)
(OUTPUT_DIR / "validation.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"Results saved to {OUTPUT_DIR}")
