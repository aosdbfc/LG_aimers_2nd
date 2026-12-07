"""LG Aimers 2기 품질 분류 실험. 설정을 확인한 뒤 위에서부터 실행합니다."""

# %% 1. Import
from pathlib import Path

from catboost import CatBoostClassifier, CatBoostRegressor
import numpy as np
import pandas as pd

from reference_models import compare_line_specialist, fit_baseline

from modeling_utils import (
    ID, PHASE_COLUMNS,
    class_target, features, fit_stack, make_estimator, metrics, predicted_labels,
    predict_stack, quality_target, save_scores, save_submission, save_validation,
    validation_indices, validation_report,
)

# %% 2. 실험 설정
PHASE = "236055"  # 온라인 예선 236055 / 오프라인 본선 236080
DATA_DIR = Path("data") / PHASE
OUTPUT_DIR = Path("runs") / PHASE
SUBMISSION_MODEL = "baseline"  # baseline / direct / stack
COMPARE_HYBRID = False  # 예선에서 라인 특화 모델도 비교하려면 True
ITERATIONS = 160
if PHASE not in PHASE_COLUMNS:
    raise ValueError("PHASE는 '236055' 또는 '236080'이어야 합니다.")
if SUBMISSION_MODEL not in ("baseline", "direct", "stack"):
    raise ValueError("SUBMISSION_MODEL은 baseline, direct, stack 중 하나여야 합니다.")
if COMPARE_HYBRID and PHASE != "236055":
    raise ValueError("라인 특화 모델 비교는 온라인 예선에서만 사용할 수 있습니다.")
if ITERATIONS < 1:
    raise ValueError("ITERATIONS는 1 이상이어야 합니다.")

# %% 3. Data Load
train = pd.read_csv(DATA_DIR / "train.csv", dtype={ID: "string"})
test = pd.read_csv(DATA_DIR / "test.csv", dtype={ID: "string"})
print(f"Train: {train.shape} | Test: {test.shape}")

# %% 4. Data Pre-processing
x, x_test = features(train, test, PHASE)
y = class_target(train)
quality = quality_target(train)
print(y.value_counts().sort_index().rename("Train class count"))

# %% 5. Train / Validation Split
fit_idx, val_idx = validation_indices(y)
x_fit, x_val = x.iloc[fit_idx], x.iloc[val_idx]
y_fit, y_val = y.iloc[fit_idx], y.iloc[val_idx]
quality_fit = quality.iloc[fit_idx]

# %% 6. Baseline | 예선 RandomForest, 본선 Decision Tree
baseline = fit_baseline(x_fit, y_fit, PHASE)
baseline_labels = predicted_labels(baseline.predict_proba(x_val))

# %% 7. CatBoost 직접 분류
direct = make_estimator(CatBoostClassifier, ITERATIONS)
direct.fit(x_fit, y_fit)
direct_labels = predicted_labels(direct.predict_proba(x_val, thread_count=2))

# %% 8. 회귀 → 분류 스태킹
stack = fit_stack(x_fit, y_fit, quality_fit, ITERATIONS)
stack_labels = predicted_labels(predict_stack(stack, x_val))

# %% 9. Validation | Macro-F1, 클래스별 Recall, 혼동행렬
validation_labels = {"baseline": baseline_labels, "direct": direct_labels, "stack": stack_labels}
report = validation_report(PHASE, train, test, x_val, y_val, validation_labels, SUBMISSION_MODEL)

# %% 10. 예선 추가 실험 | 전체 회귀와 두 라인 특화 모델 비교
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

# %% 11. Inference | 선택한 모델을 전체 학습 데이터로 다시 학습
if SUBMISSION_MODEL == "baseline":
    baseline = fit_baseline(x, y, PHASE)
    probabilities = baseline.predict_proba(x_test)
elif SUBMISSION_MODEL == "direct":
    direct.fit(x, y)
    probabilities = direct.predict_proba(x_test, thread_count=2)
else:
    stack = fit_stack(x, y, quality, ITERATIONS)
    probabilities = predict_stack(stack, x_test)

# %% 12. Submit | 제출용 CSV와 Agent 입력 저장
save_submission(test, predicted_labels(probabilities), DATA_DIR / "sample_submission.csv", OUTPUT_DIR)
save_scores(test, probabilities, OUTPUT_DIR)
save_validation(report, OUTPUT_DIR)
print(f"Results saved to {OUTPUT_DIR}")
