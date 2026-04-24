from pathlib import Path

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


FILES = [f"annual_aqi_by_county_{year}.csv" for year in range(2010, 2020)]

# Pollution-only features mapped from provided AQI files.
FEATURES = ["Days PM2.5", "Days Ozone", "Days NO2"]
TARGET = "high_risk"
RISK_SOURCE_COLS = [
    "Unhealthy for Sensitive Groups Days",
    "Unhealthy Days",
    "Very Unhealthy Days",
    "Hazardous Days",
]


def evaluate_file(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    missing = [c for c in FEATURES + RISK_SOURCE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{file_path}: missing required columns {missing}")

    # Create a binary risk label from unhealthy AQI-day burden.
    df[TARGET] = (df[RISK_SOURCE_COLS].sum(axis=1) > 0).astype(int)

    model_df = df[FEATURES + [TARGET]].dropna().copy()

    # Skip files that cannot produce a binary split.
    if model_df[TARGET].nunique() < 2:
        raise ValueError(f"{file_path}: target has only one class after preprocessing")

    X = model_df[FEATURES]
    y = model_df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(random_state=42),
    }

    rows = []

    plt.figure(figsize=(8, 6))
    for model_name, model in models.items():
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_score)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        fpr, tpr, _ = roc_curve(y_test, y_score)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")

        rows.append(
            {
                "year_file": file_path,
                "model": model_name,
                "accuracy": acc,
                "auc_roc": auc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
            }
        )

    plt.plot([0, 1], [0, 1], "k--", label="Random Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves ({Path(file_path).stem})")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"roc_{Path(file_path).stem}.png", dpi=150)
    plt.close()

    return pd.DataFrame(rows)


def main() -> None:
    all_results = []
    failures = []

    for file_path in FILES:
        if not Path(file_path).exists():
            failures.append((file_path, "file not found"))
            continue

        try:
            result_df = evaluate_file(file_path)
            all_results.append(result_df)
            print(f"Processed: {file_path}")
        except Exception as exc:
            failures.append((file_path, str(exc)))
            print(f"Failed: {file_path} -> {exc}")

    if not all_results:
        raise RuntimeError("No files were successfully processed")

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv("baseline_results_2010_2019_all_models.csv", index=False)

    # Build year column for trend visualizations.
    combined["year"] = combined["year_file"].str.extract(r"(\d{4})").astype(int)

    # Wide summary table: one row per year-file, columns are model_metric.
    summary = combined.pivot_table(
        index="year_file",
        columns="model",
        values=["accuracy", "auc_roc", "precision", "recall", "f1_score"],
    )
    summary.columns = [f"{metric}_{model}" for metric, model in summary.columns]
    summary = summary.reset_index()
    summary.to_csv("baseline_results_2010_2019_summary.csv", index=False)

    # Combined AUC trend chart by year for all models.
    plt.figure(figsize=(9, 6))
    for model_name, grp in combined.sort_values("year").groupby("model"):
        plt.plot(grp["year"], grp["auc_roc"], marker="o", linewidth=2, label=model_name)

    plt.title("AUC-ROC Trend by Year (2010-2019)")
    plt.xlabel("Year")
    plt.ylabel("AUC-ROC")
    plt.xticks(range(2010, 2020))
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig("auc_trend_2010_2019.png", dpi=150)
    plt.close()

    print("\nSaved:")
    print("- baseline_results_2010_2019_all_models.csv")
    print("- baseline_results_2010_2019_summary.csv")
    print("- auc_trend_2010_2019.png")

    if failures:
        failure_df = pd.DataFrame(failures, columns=["year_file", "error"])
        failure_df.to_csv("baseline_results_2010_2019_failures.csv", index=False)
        print("- baseline_results_2010_2019_failures.csv")

        print("\nSome files failed:")
        print(failure_df.to_string(index=False))


if __name__ == "__main__":
    main()
