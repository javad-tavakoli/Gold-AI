
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score
)

# ==========================================
# GOLD AI V8 - WALK FORWARD VALIDATION
# ==========================================

DATA_FILE = Path("data/gold_ai_ml_dataset.csv")
MODEL_FILE = Path("models/gold_ai_v8_model.joblib")
RESULT_FILE = Path("data/gold_ai_v8_predictions.csv")
REPORT_FILE = Path("data/gold_ai_v8_report.json")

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

# سه مرحله آزمون زمانی
FOLDS = [
    (0.50, 0.65),
    (0.65, 0.80),
    (0.80, 1.00)
]

# فاصله محافظه‌کارانه برای جلوگیری از هم‌پوشانی برچسب‌ها
PURGE_HOURS = 4


def create_model():

    return RandomForestClassifier(
        n_estimators=500,
        max_depth=4,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )


def prepare_features(train, test):

    X_train = train[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    X_test = test[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    medians = X_train.median()

    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    return X_train, X_test, medians


def evaluate(part, threshold):

    if len(part) == 0:
        return {
            "samples": 0,
            "signals": 0,
            "wins": 0,
            "precision": None
        }

    selected = part[
        part["probability"] >= threshold
    ]

    count = len(selected)
    wins = int(selected["target"].sum())

    precision = (
        wins / count * 100
        if count else None
    )

    return {
        "samples": int(len(part)),
        "signals": int(count),
        "wins": wins,
        "losses": int(count - wins),
        "precision": (
            round(precision, 2)
            if precision is not None else None
        ),
        "coverage": round(
            count / len(part) * 100, 2
        )
    }


def main():

    print("\n========== GOLD AI V8 ==========")

    df = pd.read_csv(DATA_FILE)

    df["time"] = pd.to_datetime(
        df["time"], utc=True
    )

    df = df.sort_values(
        "time"
    ).reset_index(drop=True)

    print("TOTAL SAMPLES:", len(df))

    all_predictions = []
    fold_reports = []

    total = len(df)

    for fold_number, (train_end, test_end) in enumerate(
        FOLDS, start=1
    ):

        test_start_index = int(total * train_end)
        test_end_index = int(total * test_end)

        test = df.iloc[
            test_start_index:test_end_index
        ].copy()

        first_test_time = test["time"].min()

        cutoff_time = (
            first_test_time
            - pd.Timedelta(hours=PURGE_HOURS)
        )

        train = df[
            df["time"] < cutoff_time
        ].copy()

        print("\n========== FOLD", fold_number, "==========")

        print("TRAIN:", len(train))
        print("TEST:", len(test))

        if len(train) < 100 or len(test) < 20:
            print("FOLD SKIPPED: insufficient samples")
            continue

        X_train, X_test, medians = prepare_features(
            train, test
        )

        y_train = train["target"].astype(int)
        y_test = test["target"].astype(int)

        model = create_model()

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        predictions = (probabilities >= 0.50).astype(int)

        accuracy = accuracy_score(
            y_test, predictions
        ) * 100

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        ) * 100

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        ) * 100

        print("ACCURACY:", round(accuracy, 2), "%")
        print("PRECISION:", round(precision, 2), "%")
        print("RECALL:", round(recall, 2), "%")

        fold_result = test[
            ["time", "direction", "target"]
        ].copy()

        fold_result["probability"] = probabilities
        fold_result["prediction"] = predictions
        fold_result["fold"] = fold_number

        all_predictions.append(fold_result)

        fold_report = {
            "fold": fold_number,
            "train_samples": int(len(train)),
            "test_samples": int(len(test)),
            "accuracy": round(accuracy, 2),
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "directions": {},
            "thresholds": {}
        }

        print("\n--- BUY / SELL ---")

        for direction in ["BUY", "SELL"]:

            part = fold_result[
                fold_result["direction"] == direction
            ]

            print(
                direction,
                "| Samples:", len(part),
                "| Win rate:",
                round(part["target"].mean() * 100, 2)
                if len(part) else 0,
                "%"
            )

            fold_report["directions"][direction] = {
                "samples": int(len(part)),
                "win_rate": round(
                    part["target"].mean() * 100, 2
                ) if len(part) else None
            }

        print("\n--- THRESHOLDS ---")

        for threshold in THRESHOLDS:

            metrics = evaluate(
                fold_result, threshold
            )

            print(
                threshold,
                "| Signals:", metrics["signals"],
                "| Wins:", metrics["wins"],
                "| Precision:", metrics["precision"],
                "| Coverage:", metrics.get("coverage", 0)
            )

            fold_report["thresholds"][
                str(threshold)
            ] = metrics

        fold_reports.append(fold_report)

    if not all_predictions:
        raise ValueError("No valid walk-forward folds.")

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    print("\n========== COMBINED WALK FORWARD ==========")

    combined_report = {}

    for threshold in THRESHOLDS:

        metrics = evaluate(
            predictions_df, threshold
        )

        print(
            "THRESHOLD:", threshold,
            "| SIGNALS:", metrics["signals"],
            "| WINS:", metrics["wins"],
            "| PRECISION:", metrics["precision"],
            "| COVERAGE:", metrics.get("coverage", 0)
        )

        combined_report[str(threshold)] = metrics

    print("\n========== BUY / SELL COMBINED ==========")

    direction_report = {}

    for direction in ["BUY", "SELL"]:

        part = predictions_df[
            predictions_df["direction"] == direction
        ]

        direction_report[direction] = {}

        print("\n", direction)

        for threshold in THRESHOLDS:

            metrics = evaluate(part, threshold)

            print(
                threshold,
                "| Signals:", metrics["signals"],
                "| Wins:", metrics["wins"],
                "| Precision:", metrics["precision"]
            )

            direction_report[direction][
                str(threshold)
            ] = metrics

    # مدل نهایی برای نگهداری آزمایشی
    # این مدل برای معامله واقعی تأیید نشده است.

    X_all = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    medians = X_all.median()
    X_all = X_all.fillna(medians)

    final_model = create_model()

    final_model.fit(
        X_all,
        df["target"].astype(int)
    )

    MODEL_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(
        {
            "model": final_model,
            "features": FEATURES,
            "medians": medians.to_dict()
        },
        MODEL_FILE
    )

    predictions_df.to_csv(
        RESULT_FILE,
        index=False
    )

    report = {
        "total_samples": int(total),
        "folds": fold_reports,
        "combined_thresholds": combined_report,
        "combined_directions": direction_report,
        "warning": (
            "Experimental validation only. "
            "Not approved for live trading."
        )
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n========== SAVED ==========")
    print("MODEL:", MODEL_FILE)
    print("PREDICTIONS:", RESULT_FILE)
    print("REPORT:", REPORT_FILE)

    print("\nV8 COMPLETED.")


if __name__ == "__main__":
    main()
