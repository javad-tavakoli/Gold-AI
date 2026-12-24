
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

# ==========================================
# GOLD AI V7 - RANDOM FOREST TRAINER
# ==========================================

DATA_FILE = Path("data/gold_ai_ml_dataset.csv")
MODEL_FILE = Path("models/gold_ai_v7_model.joblib")
RESULT_FILE = Path("data/gold_ai_v7_oos_predictions.csv")
REPORT_FILE = Path("data/gold_ai_v7_report.json")

FEATURES = [
    "score",
    "atr",
    "body_atr",
    "range_atr",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "ema20_distance",
    "ema_gap",
    "return_1",
    "return_4",
    "return_8",
    "range_8",
    "range_16",
    "trend_1h",
    "trend_4h",
    "direction_value"
]

THRESHOLDS = [0.55, 0.60, 0.65]


def main():

    print("\n========== GOLD AI V7 ML TRAINER ==========")

    df = pd.read_csv(DATA_FILE)

    development = df[
        df["split"] == "DEVELOPMENT"
    ].copy()

    oos = df[
        df["split"] == "OUT_OF_SAMPLE"
    ].copy()

    if len(development) < 100 or len(oos) < 30:
        raise ValueError("Not enough training or OOS samples.")

    X_train = development[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    X_test = oos[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    y_train = development["target"].astype(int)
    y_test = oos["target"].astype(int)

    # مقدارهای گمشده فقط با داده آموزش پر می‌شوند.
    medians = X_train.median()

    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=4,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("Training samples:", len(X_train))
    print("OOS samples:", len(X_test))

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= 0.50).astype(int)

    print("\n========== BASELINE OOS ==========")

    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions) * 100, 2),
        "%"
    )

    print(
        "Precision:",
        round(precision_score(y_test, predictions, zero_division=0) * 100, 2),
        "%"
    )

    print(
        "Recall:",
        round(recall_score(y_test, predictions, zero_division=0) * 100, 2),
        "%"
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    results = oos[
        ["time", "direction", "target"]
    ].copy()

    results["win_probability"] = probabilities

    report = {
        "training_samples": int(len(X_train)),
        "oos_samples": int(len(X_test)),
        "threshold_results": {}
    }

    print("\n========== SIGNAL THRESHOLDS ==========")

    for threshold in THRESHOLDS:

        selected = probabilities >= threshold

        count = int(selected.sum())

        if count > 0:

            wins = int(y_test.to_numpy()[selected].sum())

            precision = wins / count * 100

        else:

            wins = 0
            precision = 0.0

        coverage = count / len(y_test) * 100

        print(
            f"Threshold {threshold:.2f}"
            f" | Signals: {count}"
            f" | Wins: {wins}"
            f" | Precision: {precision:.2f}%"
            f" | Coverage: {coverage:.2f}%"
        )

        report["threshold_results"][str(threshold)] = {
            "signals": count,
            "wins": wins,
            "precision_percent": round(precision, 2),
            "coverage_percent": round(coverage, 2)
        }

    results["selected_55"] = probabilities >= 0.55
    results["selected_60"] = probabilities >= 0.60
    results["selected_65"] = probabilities >= 0.65

    MODEL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "medians": medians.to_dict()
        },
        MODEL_FILE
    )

    results.to_csv(
        RESULT_FILE,
        index=False
    )

    REPORT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nMODEL SAVED:", MODEL_FILE)
    print("OOS RESULTS SAVED:", RESULT_FILE)
    print("REPORT SAVED:", REPORT_FILE)

    print("\nTraining completed.")


if __name__ == "__main__":
    main()
