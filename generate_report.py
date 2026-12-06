from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = OUT / "figures"
PDF = ROOT / "report.pdf"

def add_image(story, filename, width=16*cm, height=9*cm):
    p = FIG / filename
    if p.exists():
        story.append(Image(str(p), width=width, height=height))
        story.append(Spacer(1, 8))

def make_table(data, widths=None, font=8):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#24364b")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), font),
        ("GRID", (0,0), (-1,-1), 0.35, colors.grey),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f2f5f8")]),
        ("LEFTPADDING", (0,0), (-1,-1), 5),
        ("RIGHTPADDING", (0,0), (-1,-1), 5),
        ("TOPPADDING", (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]))
    return t

def main():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=11))
    story = []
    story += [
        Paragraph("Titanic 데이터셋 기반 특성 공학 파이프라인", styles["Title"]),
        Spacer(1, 8),
        Paragraph("머신러닝 과제 보고서", styles["Heading2"]),
        Paragraph("목표: 전처리 및 특성 선택 전략에 따른 생존 예측 성능을 동일한 홀드아웃 평가 방식으로 비교한다.", styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("1. 데이터셋 소개", styles["Heading1"]),
        Paragraph("Kaggle의 Titanic - Machine Learning from Disaster 학습 데이터(train.csv)를 사용하였다. 각 행은 승객 1명을 나타내며, 타겟 변수 Survived는 0(사망) 또는 1(생존)이다. 공식 데이터 설명에 따르면 학습 데이터는 891개 샘플을 포함한다. 데이터 출처: https://www.kaggle.com/competitions/titanic/data", styles["BodyText"]),
        Spacer(1, 6),
        Paragraph("주요 컬럼: PassengerId(승객 ID), Survived(생존 여부), Pclass(좌석 등급), Name(이름), Sex(성별), Age(나이), SibSp(형제자매/배우자 수), Parch(부모/자녀 수), Ticket(티켓 번호), Fare(요금), Cabin(객실), Embarked(승선 항구).", styles["Small"]),
        Spacer(1, 8),
    ]
    summary_path = OUT / "data_summary.csv"
    if summary_path.exists():
        d = pd.read_csv(summary_path)
        rows = [["컬럼", "자료형", "결측 수", "결측 비율(%)"]]
        for _, r in d.iterrows():
            rows.append([str(r["column"]), str(r["dtype"]), str(int(r["missing_count"])), str(r["missing_percent"])])
        story.append(make_table(rows, [4*cm, 3*cm, 3*cm, 3.5*cm], 7))
    story += [
        Spacer(1, 12),
        Paragraph("2. 탐색적 데이터 분석(EDA)", styles["Heading1"]),
        Paragraph("결측치와 분포는 실행 결과의 CSV 및 그림으로 확인하였다. Titanic 데이터에서 Age, Cabin, Embarked 등에 결측치가 존재할 수 있으며, 결측 비율은 outputs/data_summary.csv에 기록된다. 이상치는 IQR(사분위 범위) 기준으로 탐색하고, 결과는 outputs/outlier_summary.csv에 저장하였다. IQR 기준 이상치는 오류값을 확정하는 것이 아니라 분포상 추가 확인이 필요한 관측치로 해석한다.", styles["BodyText"]),
    ]
    add_image(story, "target_countplot.png", 12*cm, 7*cm)
    add_image(story, "histograms.png", 16*cm, 9*cm)
    add_image(story, "boxplots.png", 16*cm, 6*cm)
    add_image(story, "correlation_heatmap.png", 15*cm, 10*cm)
    add_image(story, "categorical_countplots.png", 16*cm, 6*cm)
    story += [
        PageBreak(),
        Paragraph("3. 특성 공학 및 실험 설계", styles["Heading1"]),
        Paragraph("파생 변수는 FamilySize = SibSp + Parch + 1, IsAlone(가족 규모가 1이면 1), FarePerPerson = Fare / FamilySize, AgeGroup(나이 구간), Title(이름에서 추출한 호칭)으로 생성하였다. 파생 변수 생성은 타겟 값을 사용하지 않는 결정적 변환으로 수행하였다.", styles["BodyText"]),
        Spacer(1, 6),
    ]
    exp_rows = [
        ["실험", "수치 결측 처리", "범주형 인코딩", "스케일링", "변수 선택"],
        ["Base", "없음(완전 사례만)", "없음(수치형만)", "없음", "없음"],
        ["Exp-1", "Mean", "One-Hot", "StandardScaler", "없음"],
        ["Exp-2", "Median", "Ordinal(Label-style)", "MinMaxScaler", "SelectFromModel"],
        ["Exp-3", "Most Frequent", "One-Hot", "RobustScaler", "SelectFromModel"],
    ]
    story.append(make_table(exp_rows, [2*cm, 3.2*cm, 3.5*cm, 3*cm, 3.2*cm], 7))
    story += [
        Spacer(1, 8),
        Paragraph("범주형 변수는 각 실험에서 최빈값으로 대체하였다. Base는 전처리 효과를 비교하기 위한 기준선으로, 수치형 원본 변수만 사용하고 결측치가 포함된 행은 제거하였다. 따라서 Base의 테스트 샘플 수는 다른 실험과 다를 수 있으며, 성능을 해석할 때 이 제한을 고려해야 한다. 데이터는 계층화된 80:20 홀드아웃 분할로 나누고 random_state=42를 사용하였다. 전처리 학습은 Pipeline 안에서 학습 데이터에만 fit하였다.", styles["BodyText"]),
        Paragraph("4. 모델 학습 및 평가", styles["Heading1"]),
        Paragraph("주요 지표는 Accuracy, Precision, Recall, F1-score, ROC-AUC이다. 기본 실험에서는 Logistic Regression을 사용하고, 기준선(Base) 및 Exp-3 구성에서 Random Forest와 비교하였다. GridSearchCV를 통해 Random Forest의 트리 수, 최대 깊이, 리프 최소 샘플 수를 5-fold 교차검증의 F1-score 기준으로 탐색하였다.", styles["BodyText"]),
        Spacer(1, 8),
    ]
    result_path = OUT / "experiment_results.csv"
    if result_path.exists():
        d = pd.read_csv(result_path)
        cols = ["Experiment", "Model", "Test samples", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
        rows = [cols]
        for _, r in d[cols].iterrows():
            rows.append([str(r["Experiment"]), str(r["Model"]), str(int(r["Test samples"]))] +
                        [f'{float(r[c]):.3f}' for c in cols[3:]])
        story.append(make_table(rows, [2*cm, 3.2*cm, 2*cm, 2*cm, 2*cm, 2*cm, 1.5*cm, 2*cm], 7))
    else:
        story.append(Paragraph("실험 결과가 아직 없습니다. main.py를 실행한 뒤 보고서를 다시 생성하세요.", styles["BodyText"]))
    story += [
        Spacer(1, 8),
        Paragraph("5. 변수 선택 및 튜닝 결과", styles["Heading1"]),
        Paragraph("SelectFromModel은 Random Forest 중요도를 활용해 중요도가 중앙값 이상인 특성을 선택하도록 구성하였다. 변수 중요도 그래프와 상세 값은 outputs/figures/feature_importance.png 및 outputs/feature_importance.csv에 저장된다. GridSearchCV 결과는 outputs/grid_search_results.csv에서 확인한다.", styles["BodyText"]),
    ]
    add_image(story, "feature_importance.png", 15*cm, 10*cm)
    add_image(story, "confusion_matrix.png", 10*cm, 8*cm)
    grid_path = OUT / "grid_search_results.csv"
    if grid_path.exists():
        gd = pd.read_csv(grid_path)
        story.append(Paragraph("GridSearchCV 결과: " + gd.iloc[0].to_json(force_ascii=False), styles["Small"]))
    story += [
        Spacer(1, 8),
        Paragraph("6. 결론 및 한계", styles["Heading1"]),
        Paragraph("실험 결과 표의 실제 수치를 기준으로 가장 높은 F1-score 및 ROC-AUC를 보인 설정을 비교하고, Accuracy만으로 모델을 결정하지 않도록 한다. One-Hot Encoding은 범주 간 순서를 가정하지 않는 장점이 있지만 특성 수가 증가할 수 있으며, Ordinal Encoding은 간단하지만 범주 사이에 인위적인 순서가 생길 수 있다. StandardScaler와 MinMaxScaler는 선형 모델에 영향을 줄 수 있고, RobustScaler는 중앙값과 사분위 범위를 사용해 극단값의 영향을 완화하도록 설계되었다. 트리 기반 모델은 일반적으로 스케일링에 덜 민감하다.", styles["BodyText"]),
        Spacer(1, 6),
        Paragraph("한계: 데이터 규모가 891개로 비교적 작고, 단일 홀드아웃 분할 결과는 분할 방식에 영향을 받을 수 있다. Base는 결측 행 제거로 평가 표본 수가 달라 직접 비교에 제한이 있다. 향후에는 동일 테스트 표본을 유지하는 공통 전처리 기준선, 반복 교차검증, 추가 모델 및 SHAP 분석으로 검증을 확장할 수 있다.", styles["BodyText"]),
        Spacer(1, 8),
        Paragraph("재현 방법: README.md의 설치 지침에 따라 환경을 구성하고 python main.py를 실행한다. 본 보고서의 결과표와 그림은 해당 실행으로 생성된 outputs 폴더에서 가져온다.", styles["Small"]),
    ]
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, rightMargin=1.6*cm, leftMargin=1.6*cm, topMargin=1.5*cm, bottomMargin=1.5*cm)
    doc.build(story)
    print(f"Report created: {PDF}")

if __name__ == "__main__":
    main()
