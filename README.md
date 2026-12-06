# Titanic Feature Engineering Pipeline

## 1. 프로젝트 목표
Titanic 생존 여부(`Survived`)를 예측하면서 결측치 처리, 범주형 인코딩, 스케일링, 파생 변수 생성, 변수 선택 전략을 비교합니다.

## 2. 데이터 다운로드
Kaggle Titanic 공식 페이지에서 `train.csv`를 다운로드하세요:
https://www.kaggle.com/competitions/titanic/data

저장 위치:
`data/train.csv`

Kaggle 계정 로그인 및 대회 규칙 동의가 필요할 수 있습니다. 데이터는 891개 샘플, 12개 컬럼으로 알려진 학습 데이터입니다.

## 3. VS Code 실행 방법 (Windows)
터미널에서 프로젝트 폴더로 이동한 다음:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

## 4. 생성되는 결과
- `outputs/data_summary.csv`: 컬럼별 자료형 및 결측치 요약
- `outputs/missing_values.csv`: 결측치 비율
- `outputs/descriptive_statistics.csv`: 기술통계
- `outputs/outlier_summary.csv`: IQR 기준 이상치 수
- `outputs/experiment_results.csv`: Base, Exp-1, Exp-2, Exp-3 및 모델 비교
- `outputs/grid_search_results.csv`: GridSearchCV 결과
- `outputs/feature_importance.csv`: 최종 Random Forest 중요도
- `outputs/figures/`: Histogram, Boxplot, Heatmap, Countplot, 혼동행렬, 중요도 그래프

## 5. 실험 설계 메모
- Base: 수치형 변수만 사용하고 결측치가 있는 행은 제외합니다. 인코딩·스케일링·변수 선택은 하지 않습니다.
- Exp-1: 수치형 평균 대체, 범주형 최빈값 대체, One-Hot Encoding, StandardScaler
- Exp-2: 수치형 중앙값 대체, 범주형 최빈값 대체, Ordinal/Label-style Encoding, MinMaxScaler, SelectFromModel
- Exp-3: 최빈값 대체, One-Hot Encoding, RobustScaler, SelectFromModel
- 데이터 분할은 고정된 random_state와 stratify를 사용합니다. 전처리는 sklearn Pipeline 안에서 학습 데이터에만 fit됩니다.
- Base는 완전 사례만 사용하므로 다른 실험과 평가 샘플 수가 다를 수 있습니다. 보고서에서 이 점을 명시하세요.
- 결과 수치는 실행 환경에 따라 실제 실행 결과를 사용하며, 보고서에 임의의 수치를 쓰지 마세요.

## 6. 주의
이 코드는 학습/평가용 Titanic `train.csv`를 대상으로 합니다. Kaggle의 `test.csv`에는 정답이 없으므로, 여기서 계산한 Accuracy/F1/ROC-AUC는 별도의 stratified holdout split 기준입니다.

## 7. PDF 보고서 생성
실험을 먼저 실행한 다음:

```powershell
python generate_report.py
```

`report.pdf`가 생성됩니다. 결과 수치는 실제 `main.py` 실행 결과에서 가져오므로, 보고서를 제출하기 전에 그래프와 해석을 확인하고 본인 말로 최종 검토하세요.
