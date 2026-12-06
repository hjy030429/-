from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train.csv"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"데이터 파일이 없습니다: {DATA_PATH}\n"
            "Kaggle Titanic의 train.csv를 다운로드해 data/train.csv에 넣어 주세요."
        )
    df = pd.read_csv(DATA_PATH)
    if "Survived" not in df.columns:
        raise ValueError("train.csv에 Survived 타겟 컬럼이 없습니다.")
    if len(df) < 500:
        raise ValueError(f"샘플 수가 500개 미만입니다: {len(df)}")
    return df

def feature_engineer(df):
    """결정적 파생 변수 생성. 타겟이나 전체 데이터의 통계값을 사용하지 않는다."""
    x = df.copy()
    x["FamilySize"] = x["SibSp"].fillna(0) + x["Parch"].fillna(0) + 1
    x["IsAlone"] = (x["FamilySize"] == 1).astype(int)
    x["FarePerPerson"] = x["Fare"] / x["FamilySize"].replace(0, 1)
    x["AgeGroup"] = pd.cut(
        x["Age"], bins=[-np.inf, 12, 18, 35, 60, np.inf],
        labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"]
    ).astype("object")
    # 이름에서 호칭 추출. 희귀 호칭은 모델이 처리할 수 있도록 문자열로 유지한다.
    if "Name" in x:
        x["Title"] = x["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).fillna("Unknown")
    return x

def save_eda(df):
    # 데이터 요약
    df.shape and pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values,
        "missing_count": df.isna().sum().values,
        "missing_percent": (df.isna().mean().values * 100).round(2)}).to_csv(OUT / "data_summary.csv", index=False)
    df.describe(include="all").transpose().to_csv(OUT / "descriptive_statistics.csv")
    (df.isna().mean().mul(100).sort_values(ascending=False).rename("missing_percent")
       .to_csv(OUT / "missing_values.csv", header=True))

    sns.set_theme(style="whitegrid")
    # Target countplot
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Survived")
    plt.title("Target Distribution: Survived")
    plt.tight_layout()
    plt.savefig(FIG / "target_countplot.png", dpi=160)
    plt.close()

    # Histograms
    numeric = [c for c in ["Age", "Fare", "SibSp", "Parch", "FamilySize"] if c in df.columns]
    eng = feature_engineer(df)
    for c in ["FamilySize", "FarePerPerson"]:
        if c in eng and c not in numeric:
            numeric.append(c)
    eng[numeric].hist(figsize=(12, 8), bins=25)
    plt.suptitle("Numeric Feature Histograms")
    plt.tight_layout()
    plt.savefig(FIG / "histograms.png", dpi=160)
    plt.close()

    # Boxplots
    box_cols = [c for c in ["Age", "Fare", "FamilySize", "FarePerPerson"] if c in eng.columns]
    fig, axes = plt.subplots(1, len(box_cols), figsize=(4 * len(box_cols), 4))
    if len(box_cols) == 1:
        axes = [axes]
    for ax, c in zip(axes, box_cols):
        sns.boxplot(y=eng[c], ax=ax)
        ax.set_title(f"Boxplot: {c}")
    plt.tight_layout()
    plt.savefig(FIG / "boxplots.png", dpi=160)
    plt.close()

    # Correlation heatmap: numeric features only
    corr_cols = [c for c in ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone", "FarePerPerson"] if c in eng]
    plt.figure(figsize=(10, 7))
    sns.heatmap(eng[corr_cols].corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIG / "correlation_heatmap.png", dpi=160)
    plt.close()

    # Categorical barplots
    cat_cols = [c for c in ["Sex", "Pclass", "Embarked", "AgeGroup"] if c in eng.columns]
    fig, axes = plt.subplots(1, len(cat_cols), figsize=(4 * len(cat_cols), 4))
    if len(cat_cols) == 1:
        axes = [axes]
    for ax, c in zip(axes, cat_cols):
        sns.countplot(data=eng, x=c, ax=ax)
        ax.set_title(f"Countplot: {c}")
        ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(FIG / "categorical_countplots.png", dpi=160)
    plt.close()

    # Outlier summary using IQR
    rows = []
    for c in ["Age", "Fare", "SibSp", "Parch", "FamilySize", "FarePerPerson"]:
        if c in eng:
            s = pd.to_numeric(eng[c], errors="coerce").dropna()
            q1, q3 = s.quantile(.25), s.quantile(.75)
            iqr = q3 - q1
            count = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            rows.append({"feature": c, "Q1": q1, "Q3": q3, "IQR": iqr, "outlier_count_IQR": count})
    pd.DataFrame(rows).to_csv(OUT / "outlier_summary.csv", index=False)

def build_pipeline(numeric_features, categorical_features, impute_num, encoding, scaler, feature_selection):
    if impute_num == "mean":
        num_imputer = SimpleImputer(strategy="mean")
    elif impute_num == "median":
        num_imputer = SimpleImputer(strategy="median")
    else:
        num_imputer = SimpleImputer(strategy="most_frequent")

    scale_map = {"none": "passthrough", "standard": StandardScaler(),
                 "minmax": MinMaxScaler(), "robust": RobustScaler()}
    num_pipe = Pipeline([("imputer", num_imputer), ("scaler", scale_map[scaler])])

    cat_steps = [("imputer", SimpleImputer(strategy="most_frequent"))]
    if encoding == "onehot":
        cat_steps.append(("encoder", OneHotEncoder(handle_unknown="ignore")))
    elif encoding == "ordinal":
        cat_steps.append(("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))
    cat_pipe = Pipeline(cat_steps)

    transformers = []
    if numeric_features:
        transformers.append(("num", num_pipe, numeric_features))
    if categorical_features:
        transformers.append(("cat", cat_pipe, categorical_features))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    steps = [("preprocessor", preprocessor)]
    if feature_selection:
        steps.append(("selector", SelectFromModel(
            RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE),
            threshold="median"
        )))
    steps.append(("classifier", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)))
    return Pipeline(steps)

def metrics_for(y_true, pred, prob):
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, prob)
    }

def run_experiments(df):
    data = feature_engineer(df)
    y = data["Survived"].astype(int)
    # Exclude direct identifiers/free-text identifiers and target.
    candidate = [c for c in ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
                              "FamilySize", "IsAlone", "FarePerPerson", "AgeGroup", "Title"] if c in data]
    X = data[candidate]
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    experiments = [
        # Base: raw numeric variables only, no imputation/scaling/encoding/selection.
        {"name": "Base", "impute": "none", "encoding": "none", "scaler": "none", "selection": False},
        {"name": "Exp-1", "impute": "mean", "encoding": "onehot", "scaler": "standard", "selection": False},
        {"name": "Exp-2", "impute": "median", "encoding": "ordinal", "scaler": "minmax", "selection": True},
        {"name": "Exp-3", "impute": "most_frequent", "encoding": "onehot", "scaler": "robust", "selection": True},
    ]
    results = []
    model_results = []
    for exp in experiments:
        if exp["name"] == "Base":
            base_cols = [c for c in ["Pclass", "Age", "SibSp", "Parch", "Fare"] if c in X_train]
            # Baseline deliberately uses complete cases, with no imputation, encoding or scaling.
            train_mask = X_train[base_cols].notna().all(axis=1)
            test_mask = X_test[base_cols].notna().all(axis=1)
            model = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, class_weight=None)
            model.fit(X_train.loc[train_mask, base_cols], y_train.loc[train_mask])
            pred = model.predict(X_test.loc[test_mask, base_cols])
            prob = model.predict_proba(X_test.loc[test_mask, base_cols])[:, 1]
            m = metrics_for(y_test.loc[test_mask], pred, prob)
            m.update({"Experiment": "Base", "Model": "Random Forest", "Test samples": int(test_mask.sum()),
                      "Imputation": "None (complete cases)", "Encoding": "None", "Scaling": "None", "Feature Selection": "No"})
            results.append(m)
            model_results.append(("Base", "Random Forest", model, base_cols, None))
            continue

        pipe = build_pipeline(numeric, categorical, exp["impute"], exp["encoding"], exp["scaler"], exp["selection"])
        # Same split and feature set across experiments. Preprocessing is fitted only on training split.
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        m = metrics_for(y_test, pred, prob)
        m.update({"Experiment": exp["name"], "Model": "Logistic Regression", "Test samples": len(y_test),
                  "Imputation": exp["impute"], "Encoding": exp["encoding"], "Scaling": exp["scaler"],
                  "Feature Selection": "Yes" if exp["selection"] else "No"})
        results.append(m)
        model_results.append((exp["name"], "Logistic Regression", pipe, candidate, None))

    # Additional model comparison on the strongest preprocessing recipe: Random Forest vs Logistic Regression.
    best_recipe = experiments[-1]
    rf_pipe = build_pipeline(numeric, categorical, best_recipe["impute"], best_recipe["encoding"],
                             best_recipe["scaler"], best_recipe["selection"])
    rf_pipe.set_params(classifier=RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE))
    rf_pipe.fit(X_train, y_train)
    rf_pred = rf_pipe.predict(X_test)
    rf_prob = rf_pipe.predict_proba(X_test)[:, 1]
    rf_m = metrics_for(y_test, rf_pred, rf_prob)
    rf_m.update({"Experiment": "Exp-3", "Model": "Random Forest", "Test samples": len(y_test),
                 "Imputation": best_recipe["impute"], "Encoding": best_recipe["encoding"], "Scaling": best_recipe["scaler"],
                 "Feature Selection": "Yes"})
    results.append(rf_m)
    model_results.append(("Exp-3", "Random Forest", rf_pipe, candidate, None))

    result_df = pd.DataFrame(results)
    cols = ["Experiment", "Model", "Imputation", "Encoding", "Scaling", "Feature Selection",
            "Test samples", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    result_df[cols].to_csv(OUT / "experiment_results.csv", index=False, float_format="%.4f")

    # Confusion matrix for the final model (Exp-3 Random Forest)
    cm = confusion_matrix(y_test, rf_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Predicted 0", "Predicted 1"], yticklabels=["Actual 0", "Actual 1"])
    plt.title("Confusion Matrix: Exp-3 Random Forest")
    plt.tight_layout()
    plt.savefig(FIG / "confusion_matrix.png", dpi=160)
    plt.close()

    # Feature importance from the final RF pipeline, where possible.
    try:
        pre = rf_pipe.named_steps["preprocessor"]
        names = pre.get_feature_names_out()
        selector = rf_pipe.named_steps.get("selector")
        if selector is not None:
            names = names[selector.get_support()]
        clf = rf_pipe.named_steps["classifier"]
        importances = clf.feature_importances_
        imp_df = pd.DataFrame({"feature": names, "importance": importances}).sort_values("importance", ascending=False)
        imp_df.to_csv(OUT / "feature_importance.csv", index=False)
        plt.figure(figsize=(9, 6))
        sns.barplot(data=imp_df.head(15), x="importance", y="feature")
        plt.title("Top Feature Importances: Exp-3 Random Forest")
        plt.tight_layout()
        plt.savefig(FIG / "feature_importance.png", dpi=160)
        plt.close()
    except Exception as e:
        print("Feature importance visualization skipped:", e)

    # GridSearchCV bonus: tune a small, reproducible parameter grid for the Exp-3 RF pipeline.
    try:
        tune_pipe = build_pipeline(numeric, categorical, "most_frequent", "onehot", "robust", True)
        tune_pipe.set_params(classifier=RandomForestClassifier(random_state=RANDOM_STATE))
        grid = GridSearchCV(
            tune_pipe,
            {"classifier__n_estimators": [150, 300],
             "classifier__max_depth": [None, 8],
             "classifier__min_samples_leaf": [1, 3]},
            cv=5, scoring="f1", n_jobs=-1, refit=True
        )
        grid.fit(X_train, y_train)
        gpred = grid.predict(X_test)
        gprob = grid.predict_proba(X_test)[:, 1]
        grid_summary = metrics_for(y_test, gpred, gprob)
        pd.DataFrame([{"best_params": str(grid.best_params_), "best_cv_f1": grid.best_score_,
                       **grid_summary}]).to_csv(OUT / "grid_search_results.csv", index=False, float_format="%.4f")
        print("\nGridSearchCV best parameters:", grid.best_params_)
        print("GridSearchCV best CV F1:", round(grid.best_score_, 4))
    except Exception as e:
        print("GridSearchCV skipped due to error:", e)

    print("\n=== EXPERIMENT RESULTS ===")
    print(result_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)))
    print("\n=== TARGET DISTRIBUTION ===")
    print(df["Survived"].value_counts().rename(index={0: "Did not survive", 1: "Survived"}).to_string())
    print(f"\nOutputs saved in: {OUT}")
    return result_df

def main():
    df = load_data()
    print("=== DATASET OVERVIEW ===")
    print("Shape:", df.shape)
    print("\nColumns and dtypes:")
    print(df.dtypes.to_string())
    print("\nMissing values:")
    print(df.isna().sum().to_string())
    print("\nTarget distribution:")
    print(df["Survived"].value_counts().to_string())
    save_eda(df)
    run_experiments(df)
    print("\n완료: outputs 폴더의 CSV와 figures 폴더의 그래프를 확인하세요.")
    print("실행 결과를 확인한 뒤 report.pdf 보고서를 작성하세요.")

if __name__ == "__main__":
    main()
