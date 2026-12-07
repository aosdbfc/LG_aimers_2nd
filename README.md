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

## 모델링 비교

| 접근 | 코드와 검증 |
| --- | --- |
| 공식 베이스라인 재구현 | `baseline` · 예선 RandomForest, 본선 Decision Tree |
| CatBoost 직접 분류 | `direct` · 센서와 라인·제품의 범주를 사용해 등급 예측 |
| 회귀 → 분류 스태킹 | `stack` · Out-of-Fold 품질 추정값을 등급 분류에 추가 |
| 예선 Private 1위에서 착안한 실험 | `--compare-hybrid` · 전체 회귀의 등급 변환과 두 라인 특화 분류기를 적용한 결과 비교 |

베이스라인부터 같은 층화 홀드아웃에서 비교합니다. 검증 결과는 Macro-F1, 클래스별 Recall과 표본 수, 혼동행렬로 확인합니다. [공식 코드·1위 팀 풀이와 모델링 인사이트](docs/modeling.md)

## 품질 검토 Agent

학습 코드는 `validation.json`, `predictions.csv`, `submission.csv`를 생성합니다. Agent는 실행 명령에 따라 로컬 결과를 읽고, 사용한 도구 목록(`tool_trace`)과 판단 근거를 JSON으로 반환합니다.

| 명령 | 근거 | 결과 |
| --- | --- | --- |
| `summary` | 검증 보고서 | 비교 모델별 Macro-F1과 클래스별 Recall·혼동행렬 |
| `group` | 라인 또는 제품 코드별 검증 통계 | 건수, 등급별 표본 수, 관측되지 않은 등급 |
| `product` | 제품별 예측 등급과 모델 점수 | 기준 미달·초과 예측 또는 낮은 모델 점수에 대한 검토 플래그 |

Agent는 규칙 기반으로 조회와 판단을 연결합니다. 제품별 점수가 기본 임계값 0.70보다 낮거나 등급이 0·2로 예측되면 `review_required`를 반환합니다. 점수에는 확률 보정을 적용하기 전의 모델 출력을 사용합니다. `no_flag`는 현재 검토 규칙에 해당하는 사유가 없음을 의미합니다. 출하와 품질 판정은 담당자가 결정합니다.

## 원본 CSV로 실행

Python 3.10 이상이 필요합니다. 이용 조건상 사용할 수 있는 단계의 `train.csv`와 `test.csv`를 `data/<대회번호>/`에 둡니다. 단계별 입력 스키마를 따르며 데이터는 로컬 경로에서 읽습니다.

```bash
python -m pip install -r requirements.txt
python quality_model.py --phase 236055 --data-dir data/236055 --out runs/236055 --model baseline --compare-hybrid
python quality_model.py --phase 236080 --data-dir data/236080 --out runs/236080 --model baseline
```

`--model`은 `predictions.csv`에 기록할 모델을 선택합니다. `baseline`, `direct`, `stack`의 검증 수치는 어느 모델을 선택해도 함께 기록됩니다. 예선의 `--compare-hybrid`는 라인 특화 비교 결과를 검증 보고서에 추가합니다.

학습을 마친 뒤 예선 결과에서 모델 비교 요약과 라인별 검증 통계를 조회할 수 있습니다. 제품 조회 시에는 `predictions.csv`에 있는 제품 ID를 입력합니다.

```bash
python quality_agent.py --artifacts runs/236055 summary
python quality_agent.py --artifacts runs/236055 group LINE T050304
python quality_agent.py --artifacts runs/236055 product "<PRODUCT_ID>"
```

`submission.csv`는 테스트 파일 순서로 `PRODUCT_ID`, `Y_Class`를 기록합니다. 원본 데이터, 압축 파일과 실행 결과 경로는 Git에서 제외합니다.

## 코드

- [`quality_model.py`](quality_model.py) · 입력 확인, 분류와 스태킹, 검증·추론 결과 저장
- [`reference_models.py`](reference_models.py) · 단계별 기준 모델과 예선 라인 특화 비교
- [`quality_agent.py`](quality_agent.py) · 성능 비교, 그룹별 조회와 제품별 검토 플래그
