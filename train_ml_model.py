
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
# GOLD AI V7 - MODEL DIAGNOSTICS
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

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]


def evaluate_group(part, threshold):

    if len(part) == 0:
        return {}

    selected = part[
        part["win_probability"] >= threshold
    ]

    count = len(selected)

    wins = int(selected["target"].sum())

    precision = (
        wins / count * 100
        if count else 0
    )

    return {
        "samples": int(len(part)),
        "signals": int(count),
        "wins": wins,
        "losses": int(count - wins),
        "precision_percent": round(precision, 2),
        "coverage_percent": round(
            count / len(part) * 100, 2
        )
    }


def main():

    print("\n========== GOLD AI V7 DIAGNOSTICS ==========")

    df = pd.read_csv(DATA_FILE)

    development = df[
        df["split"] == "DEVELOPMENT"
    ].copy()

    oos = df[
        df["split"] == "OUT_OF_SAMPLE"
    ].copy()

    X_train = development[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    X_test = oos[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    y_train = development["target"].astype(int)
    y_test = oos["target"].astype(int)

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

    print("Training:", len(X_train))
    print("OOS:", len(X_test))

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= 0.50).astype(int)

    print("\n========== BASELINE ==========")

    majority_accuracy = max(
        y_test.mean(),
        1 - y_test.mean()
    ) * 100

    print(
        "Majority class accuracy:",
        round(majority_accuracy, 2), "%"
    )

    print(
        "Model accuracy:",
        round(accuracy_score(y_test, predictions) * 100, 2),
        "%"
    )

    print(
        "Precision:",
        round(precision_score(
            y_test, predictions, zero_division=0
        ) * 100, 2),
        "%"
    )

    print(
        "Recall:",
        round(recall_score(
            y_test, predictions, zero_division=0
        ) * 100, 2),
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
        "majority_accuracy": round(
            majority_accuracy, 2
        ),
        "model_accuracy": round(
            accuracy_score(y_test, predictions) * 100, 2
        ),
        "by_direction": {},
        "threshold_results": {},
        "feature_importance": {}
    }

    print("\n========== BUY / SELL ANALYSIS ==========")

    for direction in ["BUY", "SELL"]:

        part = results[
            results["direction"] == direction
        ]

        print("\n", direction)

        for threshold in THRESHOLDS:

            metrics = evaluate_group(part, threshold)

            print(
                f"Threshold {threshold:.2f}",
                "| Samples:", metrics.get("samples", 0),
                "| Signals:", metrics.get("signals", 0),
                "| Wins:", metrics.get("wins", 0),
                "| Precision:",
                metrics.get("precision_percent", 0),
                "%"
            )

        report["by_direction"][direction] = {
            str(t): evaluate_group(part, t)
            for t in THRESHOLDS
        }

    print("\n========== ALL SIGNAL THRESHOLDS ==========")

    for threshold in THRESHOLDS:

        metrics = evaluate_group(results, threshold)

        print(
            f"Threshold {threshold:.2f}",
            "| Signals:", metrics.get("signals", 0),
            "| Wins:", metrics.get("wins", 0),
            "| Losses:", metrics.get("losses", 0),
            "| Precision:",
            metrics.get("precision_percent", 0),
            "%",
            "| Coverage:",
            metrics.get("coverage_percent", 0),
            "%"
        )

        report["threshold_results"][str(threshold)] = metrics

    print("\n========== FEATURE IMPORTANCE ==========")

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    for _, row in importance.iterrows():

        print(
            row["feature"],
            ":",
            round(row["importance"], 4)
        )

        report["feature_importance"][
            row["feature"]
        ] = round(float(row["importance"]), 6)

    results["selected_55"] = probabilities >= 0.55
    results["selected_60"] = probabilities >= 0.60
    results["selected_65"] = probabilities >= 0.65

    MODEL_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    RESULT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    MODEL_FILE.parent.mkdir(
        parents=True, exist_ok=True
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

    print("\n========== SAVED ==========")
    print("MODEL:", MODEL_FILE)
    print("RESULTS:", RESULT_FILE)
    print("REPORT:", REPORT_FILE)

    print("\nDiagnostics completed.")


if __name__ == "__main__":
    main()
