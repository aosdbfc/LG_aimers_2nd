# LG Aimers 2기 | 스마트 공장 품질 분류와 검토 Agent

공정 센서와 생산 정보를 사용해 제품을 **기준 미달(0) · 적합(1) · 기준 초과(2)**로 분류합니다. 모델의 예측을 제품별 검토 사유와 라인별 성능으로 연결해, 품질 담당자가 어떤 결과부터 확인할지 보여주는 포트폴리오입니다.

## 대회 참여 경험

- **성과** · LG Aimers 2기 오프라인 본선 진출.
- **가설과 분석** · 생산 라인과 제품 코드에 따라 센서값의 분포가 달라질 수 있다는 가설을 세우고, `LINE`과 `PRODUCT_CODE`별 분포를 비교했습니다.
- **모델링** · CatBoost를 사용해 품질 등급을 분류하고, 연속형 품질 수치 `Y_Quality`의 회귀 예측을 분류 입력에 결합하는 방법을 검토했습니다.

아래 학습 코드, 합성 실험과 Agent는 대회 경험을 바탕으로 재구현한 포트폴리오입니다.

## 데이터와 평가

| 구분 | 타임스탬프 | 비식별 공정 변수 | 공식 자료 |
| --- | --- | ---: | --- |
| 온라인 예선 `236055` | `TIMESTAMP` 포함 | 2,875개 | [대회 안내](https://dacon.io/competitions/official/236055/overview/description) · [데이터](https://dacon.io/competitions/official/236055/data) |
| 오프라인 본선 `236080` | 제공 컬럼에서 제외 | 3,326개 | [대회 안내](https://dacon.io/competitions/official/236080/overview/description) · [데이터](https://dacon.io/competitions/official/236080/data) |

두 단계 모두 목표값은 `Y_Class`입니다. 공통 입력은 `LINE`, `PRODUCT_CODE`, 비식별 공정 변수입니다. 대회 분류 지표인 **Macro-F1**은 세 등급의 F1을 같은 비중으로 평균합니다. 검증 결과에 클래스별 Recall, 표본 수, 혼동행렬도 함께 저장합니다. [공식 평가 규칙](https://dacon.io/competitions/official/236055/overview/rules)

원본 CSV는 데이콘의 각 데이터 탭에서 계정 접근 권한과 이용 조건을 확인해 확보합니다. 2026년 12월 7일 확인 시 예선 다운로드는 로그인이 필요했고 본선은 다운로드 기간이 종료되어 있었습니다. 이 저장소의 데모는 코드에서 생성한 합성 데이터로 실행됩니다.

## 학습과 검증

1. **입력 검증** · 단계별 공정 변수 수와 컬럼 이름, 제품 ID 중복, 타깃을 검사합니다. 제품 ID는 결과를 다시 연결하는 키로 사용합니다. 온라인 데이터에서는 시각을 시간대와 요일로 바꿉니다.
2. **직접 분류** · `LINE`과 `PRODUCT_CODE`를 범주형 입력으로 사용하는 CatBoost 분류기를 학습합니다. 공정 센서의 결측값은 CatBoost에서 처리합니다.
3. **회귀 → 분류** · 학습 구간에서 교차 검증 폴드별로 `Y_Quality`를 예측합니다. 각 행은 그 행을 보지 않은 회귀 모델의 예측값을 받습니다. 검증과 추론에서는 해당 학습 구간에서 학습한 회귀 모델의 추정값을 분류기에 전달합니다.
4. **동일 조건 비교** · 두 모델을 같은 층화 홀드아웃(검증 25%, seed 42)에서 비교합니다. 출력에 사용할 모델은 `--model`로 지정하고, 비교가 끝나면 해당 모델을 전체 학습 데이터로 다시 학습합니다.

라인과 제품 코드별 결과를 볼 때는 클래스별 표본 수도 함께 확인합니다. 실제 공정 적용을 검토할 때는 예선 데이터의 시간 순서 분할과 미관측 라인·제품에 대한 별도 검증이 필요합니다. 표본과 분포가 다른 실제 공정의 성능은 별도의 검증으로 측정해야 합니다.

## 품질 검토 Agent

학습 코드는 `validation.json`, `predictions.csv`, `submission.csv`를 생성합니다. Agent는 실행 명령에 따라 로컬 결과를 읽고, 사용한 도구 목록(`tool_trace`)과 판단 근거를 JSON으로 반환합니다.

| 명령 | 근거 | 결과 |
| --- | --- | --- |
| `summary` | 검증 보고서 | 두 모델의 Macro-F1과 클래스별 Recall·혼동행렬 |
| `group` | 라인 또는 제품 코드별 검증 통계 | 건수, 등급별 표본 수, 관측되지 않은 등급 |
| `product` | 제품별 예측 등급과 모델 점수 | 기준 미달·초과 예측 또는 낮은 모델 점수에 대한 검토 플래그 |

Agent는 규칙 기반으로 조회와 판단을 연결합니다. 제품별 점수가 기본 임계값 0.70보다 낮거나 등급이 0·2로 예측되면 `review_required`를 반환합니다. 점수에는 확률 보정을 적용하기 전의 모델 출력을 사용합니다. `no_flag`는 현재 검토 규칙에 해당하는 사유가 없음을 의미합니다. 출하와 품질 판정은 담당자가 결정합니다.

## 빠른 실행

Python 3.10 이상이 필요합니다. 합성 데모는 API 키나 대회 데이터 없이 실행됩니다.

```bash
python -m pip install -r requirements.txt
python quality_model.py --phase 236055 --demo --out runs/demo-236055
python quality_model.py --phase 236080 --demo --model stack --out runs/demo-236080

python quality_agent.py --artifacts runs/demo-236055 summary
python quality_agent.py --artifacts runs/demo-236055 group LINE DEMO-L1
python quality_agent.py --artifacts runs/demo-236055 product DEMO-0541
```

`DEMO-0541` 예제에서는 예측 등급이 1이지만 모델 점수가 약 0.592여서 `low_model_score`와 `review_required`가 반환됩니다.

### 합성 데모 실행 결과

| 데모 형식 | 직접 분류 Macro-F1 | 회귀 → 분류 Macro-F1 |
| --- | ---: | ---: |
| 온라인 예선 형태 (`236055`) | 0.5611 | 0.6289 |
| 오프라인 본선 형태 (`236080`) | 0.5932 | 0.7301 |

단계별로 생성한 공정 변수 24개의 합성 데이터에서 학습 540행 중 135행을 검증에 사용했습니다. 두 실험의 합성 표본은 서로 다릅니다. 표의 점수는 각각의 데모 안에서 모델 흐름을 확인한 결과이며, 공식 리더보드 점수와 실제 데이터 검증 결과는 별도입니다.

### 원본 CSV로 실행

이용 조건상 사용할 수 있는 단계의 `train.csv`와 `test.csv`를 `data/<대회번호>/`에 둡니다. 단계별 입력 스키마를 따르며 데이터는 로컬 경로에서 읽습니다.

```bash
python quality_model.py --phase 236055 --data-dir data/236055 --out runs/236055
python quality_model.py --phase 236080 --data-dir data/236080 --out runs/236080 --model stack
```

`submission.csv`는 테스트 파일 순서로 `PRODUCT_ID`, `Y_Class`를 기록합니다. 원본 데이터, 압축 파일과 실행 결과 경로는 Git에서 제외합니다.

## 코드

- [`quality_model.py`](quality_model.py) · 입력 확인, 분류와 스태킹, 검증·추론 결과 저장
- [`quality_agent.py`](quality_agent.py) · 성능 비교, 그룹별 조회와 제품별 검토 플래그
