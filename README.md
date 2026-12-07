# LG Aimers 2기 | 스마트 공장 품질 분류와 검토 Agent

공정 센서와 생산 정보를 사용해 제품을 **기준 미달(0) · 적합(1) · 기준 초과(2)**로 분류합니다. 모델의 예측을 제품별 검토 사유와 라인별 성능으로 연결해, 품질 담당자가 어떤 결과부터 확인할지 보여주는 포트폴리오입니다.

## 대회 참여 경험

- **성과** · LG Aimers 2기 오프라인 본선 진출.
- **가설과 분석** · 생산 라인과 제품 코드에 따라 센서값의 분포가 달라질 수 있다는 가설을 세우고, `LINE`과 `PRODUCT_CODE`별 분포를 비교했습니다.
- **모델링** · CatBoost를 사용해 품질 등급을 분류하고, 연속형 품질 수치 `Y_Quality`의 회귀 예측을 분류 입력에 결합하는 방법을 검토했습니다.

아래 학습 코드와 품질 검토 Agent는 대회 경험을 바탕으로 재구현했습니다.

## 데이터와 평가

| 구분 | 타임스탬프 | 비식별 공정 변수 | 공식 자료 |
| --- | --- | ---: | --- |
| 온라인 예선 `236055` | `TIMESTAMP` 포함 | 2,875개 | [대회 안내](https://dacon.io/competitions/official/236055/overview/description) · [데이터](https://dacon.io/competitions/official/236055/data) |
| 오프라인 본선 `236080` | 제공 컬럼에서 제외 | 3,326개 | [대회 안내](https://dacon.io/competitions/official/236080/overview/description) · [데이터](https://dacon.io/competitions/official/236080/data) |

두 단계 모두 목표값은 `Y_Class`입니다. 공통 입력은 `LINE`, `PRODUCT_CODE`, 비식별 공정 변수입니다. 대회 분류 지표인 **Macro-F1**은 세 등급의 F1을 같은 비중으로 평균합니다. 검증 결과에 클래스별 Recall, 표본 수, 혼동행렬도 함께 저장합니다. [공식 평가 규칙](https://dacon.io/competitions/official/236055/overview/rules)

원본 CSV는 데이콘의 각 데이터 탭에서 계정 접근 권한과 이용 조건을 확인해 확보합니다. 2026년 12월 7일 확인 시 예선 다운로드는 로그인이 필요했고 본선은 다운로드 기간이 종료되어 있었습니다. 이 저장소의 재구현 모델은 원본 데이터로 평가하기 전입니다.

## 모델링 노트북

각 노트북은 **데이터 로드 → 전처리 → 학습 → 검증 → 테스트 추론 → 제출 CSV 저장** 순으로 위에서부터 실행합니다. 같은 대회 데이터에서는 동일한 층화 검증 분할(25%, seed 42)을 사용해 결과를 비교합니다.

| 버전 | 모델링·전처리 | 비교할 점 |
| --- | --- | --- |
| [01. Baseline](notebooks/01_baseline.ipynb) | 예선 RandomForest / 본선 Decision Tree, 결측 0 대체 | 단계별 공식 기준 모델의 성능 |
| [02. CatBoost](notebooks/02_catboost.ipynb) | 센서 결측을 유지하고 라인·제품 코드를 범주형으로 처리 | 최소 전처리에서의 직접 분류 성능 |
| [03. 라인별 전처리](notebooks/03_line_preprocessing.ipynb) | 라인별 결측률을 확인하고 같은 라인의 학습 중앙값으로 대체 | 02와 동일한 CatBoost에서 전처리의 영향 |
| [04. 회귀·분류 스태킹](notebooks/04_regression_classification_stack.ipynb) | 02의 입력에 Out-of-Fold 품질 회귀 추정값을 추가 | 품질 추정값이 0·2 Recall과 혼동행렬에 미치는 영향 |
| [05. 예선 1위 풀이 응용](notebooks/05_online_line_specialist.ipynb) | 전역 회귀를 등급화하고 두 라인만 별도 분류기로 예측 | 대상 라인의 별도 모델 적용 전후 성능 |

공식 코드와 1위 팀이 사용한 방법, 재구현 과정에서 선택한 조건은 [모델링 노트](docs/modeling.md)에서 확인할 수 있습니다.

## 원본 CSV로 실행

Python 3.10 이상 환경에서 `python -m pip install -r requirements.txt`로 학습 패키지를 준비합니다. Jupyter 환경에서 원하는 노트북을 열고 단계별 `train.csv`, `test.csv`를 `data/<대회번호>/`에 둡니다. `sample_submission.csv`가 있으면 같이 둡니다.

1. 01–04 노트북의 `PHASE`를 예선 `"236055"` 또는 본선 `"236080"`으로 설정합니다. 05는 예선 데이터로 실행합니다.
2. 위에서부터 모든 셀을 실행합니다. 원본 평가 결과는 `runs/<대회번호>/<노트북 이름>/`에 저장됩니다.
3. 각 폴더의 `validation.json`에서 Macro-F1, 클래스별 Recall과 표본 수, 혼동행렬을 확인합니다. `submission.csv`는 제출 양식의 제품 ID 순서를 따릅니다. 제출 양식이 없으면 `test.csv`의 순서로 저장됩니다.

## 품질 검토 Agent

Agent는 노트북이 저장한 검증 JSON과 제품별 예측 점수를 조회합니다. 01–04의 결과에서 **요약, 라인·제품 코드별 검증 통계, 제품별 검토 사유**를 확인할 수 있습니다. 05는 모델 비교와 라인 통계를 기록합니다.

```bash
python quality_agent.py --artifacts runs/236055/02_catboost summary
python quality_agent.py --artifacts runs/236055/02_catboost group LINE T050304
python quality_agent.py --artifacts runs/236055/02_catboost product "<PRODUCT_ID>"
```

제품이 0·2로 예측되거나 모델 점수가 0.70보다 낮으면 `review_required`로 표시합니다. Agent는 확률 보정 전 모델 점수를 사용하며, 검토 사유와 조회 근거를 JSON으로 반환합니다.

## 코드

- [`modeling_utils.py`](modeling_utils.py) · 데이터 확인, 공통 분할, OOF 학습, 평가·제출 처리
- [`reference_models.py`](reference_models.py) · 단계별 기준 모델과 예선 라인 특화 모델
- [`quality_agent.py`](quality_agent.py) · 검증 리포트와 제품별 예측 근거 조회
- [`quality_model.py`](quality_model.py) · 여러 기준 모델의 통합 비교 스크립트
