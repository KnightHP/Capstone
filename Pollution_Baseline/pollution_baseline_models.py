import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def main() -> None:
    # 1. Load dataset
    default_file = "lung_cancer_never_smokers.csv"
    file_path = sys.argv[1] if len(sys.argv) > 1 else default_file

    dataset_path = Path(file_path)
    if not dataset_path.exists():
        available_csvs = sorted(p.name for p in Path(".").glob("*.csv"))
        raise FileNotFoundError(
            f"Dataset not found: {file_path}\n"
            f"Pass a dataset path as an argument, for example:\n"
            f"  python pollution_baseline_models.py <your_dataset.csv>\n"
            f"CSV files in current directory: {available_csvs}"
        )

    df = pd.read_csv(file_path)

    # 2. Define features and target
    features = ["PM2.5", "O3", "NO2"]
    target = "high_risk"

    # Validate expected columns early to avoid confusing downstream errors.
    required_columns = features + [target]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            f"Available columns are: {list(df.columns)}"
        )

    # Optional report enhancement: missing-value check and quick data summary.
    print("Missing values per column:")
    print(df[required_columns].isnull().sum())

    print("\nDataset shape:", df.shape)
    print("\nTarget distribution:")
    print(df[target].value_counts(normalize=True))

    # Drop rows with missing values in modeling columns.
    model_df = df[required_columns].dropna().copy()

    X = model_df[features]
    y = model_df[target]

    # 3. Split data into 80% train / 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 4. Train three baseline models on pollution data only
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(random_state=42),
    }

    results = []
    roc_data = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        else:
            y_score = model.decision_function(X_test)

        # 5. Calculate all requested classification metrics
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_score)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        print(f"\n{model_name}")
        print(f"Accuracy : {acc:.4f}")
        print(f"AUC-ROC  : {auc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-Score : {f1:.4f}")

        results.append(
            {
                "Model": model_name,
                "Accuracy": acc,
                "AUC-ROC": auc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
            }
        )

        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_data[model_name] = (fpr, tpr, auc)

    # 6. Generate and display ROC curves for all models on one plot
    plt.figure(figsize=(8, 6))
    for model_name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves: Pollution-Only Baseline Models")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # 7. Print a comparison table of all metrics
    comparison_df = pd.DataFrame(results).set_index("Model")
    print("\nComparison Table")
    print(comparison_df.round(4))

    # Optional report enhancement: save comparison metrics to CSV.
    comparison_df.to_csv("baseline_results.csv")
    print("\nResults saved to baseline_results.csv")


if __name__ == "__main__":
    main()
