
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
# GOLD AI V9 - PURGED WALK FORWARD
# ==========================================

DATA_FILE = Path("data/gold_ai_ml_dataset.csv")

MODEL_FILE = Path("models/gold_ai_v9_model.joblib")
RESULT_FILE = Path("data/gold_ai_v9_predictions.csv")
REPORT_FILE = Path("data/gold_ai_v9_report.json")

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

FOLDS = [
    (0.50, 0.65),
    (0.65, 0.80),
    (0.80, 1.00)
]

# هزینه فعلاً صفر است؛ بعداً باید با هزینه واقعی HivaEx جایگزین شود.
COST_R = 0.0

# ==========================================
# MODEL
# ==========================================

def create_model():

    return RandomForestClassifier(
        n_estimators=500,
        max_depth=4,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )


# ==========================================
# DATA VALIDATION
# ==========================================

def load_dataset():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required = FEATURES + [
        "time",
        "label_end_time",
        "direction",
        "target",
        "split"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["time"] = pd.to_datetime(
        df["time"], utc=True, errors="coerce"
    )

    df["label_end_time"] = pd.to_datetime(
        df["label_end_time"], utc=True, errors="coerce"
    )

    df["target"] = pd.to_numeric(
        df["target"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "time",
            "label_end_time",
            "target",
            "direction"
        ]
    ).copy()

    df = df[
        df["target"].isin([0, 1])
    ].copy()

    df = df[
        df["direction"].isin(["BUY", "SELL"])
    ].copy()

    # برچسب نباید قبل از زمان تصمیم پایان یافته باشد.
    invalid_time = (
        df["label_end_time"] < df["time"]
    )

    if invalid_time.any():
        raise ValueError(
            "Invalid label_end_time detected."
        )

    df = df.sort_values(
        "time"
    ).reset_index(drop=True)

    return df


# ==========================================
# FEATURES
# ==========================================

def prepare_features(train, test):

    X_train = train[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    X_test = test[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    medians = X_train.median()

    if medians.isna().any():
        raise ValueError(
            "Some features contain only missing values."
        )

    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    return X_train, X_test, medians


# ==========================================
# PERFORMANCE METRICS
# ==========================================

def calculate_trade_metrics(part):

    if len(part) == 0:

        return {
            "signals": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": None,
            "net_r": 0.0,
            "average_r": None,
            "max_drawdown_r": 0.0,
            "profit_factor": None
        }

    # در این دیتاست:
    # برد = +1R
    # باخت = -1R
    # هزینه معاملاتی از نتیجه کم می‌شود.

    returns = np.where(
        part["target"].to_numpy() == 1,
        1.0,
        -1.0
    )

    returns = returns - COST_R

    equity = np.cumsum(returns)

    running_peak = np.maximum.accumulate(
        np.maximum(equity, 0)
    )

    drawdown = running_peak - equity

    gross_profit = returns[
        returns > 0
    ].sum()

    gross_loss = abs(
        returns[returns < 0].sum()
    )

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else None
    )

    wins = int(
        (part["target"] == 1).sum()
    )

    losses = int(
        (part["target"] == 0).sum()
    )

    return {
        "signals": int(len(part)),
        "wins": wins,
        "losses": losses,
        "win_rate": round(
            wins / len(part) * 100, 2
        ),
        "net_r": round(
            float(returns.sum()), 2
        ),
        "average_r": round(
            float(returns.mean()), 4
        ),
        "max_drawdown_r": round(
            float(drawdown.max()), 2
        ),
        "profit_factor": (
            round(float(profit_factor), 3)
            if profit_factor is not None
            else None
        )
    }


def evaluate(part, threshold):

    selected = part[
        part["probability"] >= threshold
    ]

    metrics = calculate_trade_metrics(selected)

    metrics["samples"] = int(len(part))

    metrics["coverage"] = round(
        len(selected) / len(part) * 100, 2
    ) if len(part) else 0

    return metrics


# ==========================================
# WALK FORWARD
# ==========================================

def main():

    print("\n========== GOLD AI V9 ==========")

    df = load_dataset()

    print("TOTAL SAMPLES:", len(df))

    print(
        "DEVELOPMENT:",
        int((df["split"] == "DEVELOPMENT").sum())
    )

    print(
        "OUT OF SAMPLE:",
        int((df["split"] == "OUT_OF_SAMPLE").sum())
    )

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

        if test.empty:
            continue

        first_test_time = test["time"].min()

        # فقط نمونه‌هایی وارد آموزش می‌شوند که
        # برچسب آن‌ها پیش از شروع آزمون تمام شده باشد.

        train = df[
            (df["time"] < first_test_time)
            &
            (df["label_end_time"] < first_test_time)
        ].copy()

        print(
            "\n========== FOLD",
            fold_number,
            "=========="
        )

        print("TRAIN:", len(train))
        print("TEST:", len(test))

        if len(train) < 100 or len(test) < 20:

            print(
                "FOLD SKIPPED: insufficient samples"
            )

            continue

        if train["target"].nunique() < 2:

            print(
                "FOLD SKIPPED: only one training class"
            )

            continue

        X_train, X_test, medians = prepare_features(
            train, test
        )

        y_train = train["target"].astype(int)
        y_test = test["target"].astype(int)

        model = create_model()

        model.fit(
            X_train,
            y_train
        )

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        predictions = (
            probabilities >= 0.50
        ).astype(int)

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

        print(
            "ACCURACY:",
            round(accuracy, 2),
            "%"
        )

        print(
            "PRECISION:",
            round(precision, 2),
            "%"
        )

        print(
            "RECALL:",
            round(recall, 2),
            "%"
        )

        fold_result = test[
            [
                "time",
                "label_end_time",
                "direction",
                "target"
            ]
        ].copy()

        fold_result["probability"] = probabilities
        fold_result["prediction"] = predictions
        fold_result["fold"] = fold_number

        all_predictions.append(
            fold_result
        )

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

        # ==================================
        # BUY / SELL
        # ==================================

        print("\n--- BUY / SELL ---")

        for direction in ["BUY", "SELL"]:

            part = fold_result[
                fold_result["direction"] == direction
            ]

            metrics = calculate_trade_metrics(
                part
            )

            print(
                direction,
                "| Samples:", len(part),
                "| Win rate:", metrics["win_rate"],
                "| Net R:", metrics["net_r"]
            )

            fold_report["directions"][
                direction
            ] = metrics

        # ==================================
        # THRESHOLDS
        # ==================================

        print("\n--- THRESHOLDS ---")

        for threshold in THRESHOLDS:

            metrics = evaluate(
                fold_result,
                threshold
            )

            print(
                threshold,
                "| Signals:", metrics["signals"],
                "| Wins:", metrics["wins"],
                "| Precision:", metrics["win_rate"],
                "| Net R:", metrics["net_r"],
                "| PF:", metrics["profit_factor"],
                "| DD:", metrics["max_drawdown_r"],
                "| Coverage:", metrics["coverage"]
            )

            fold_report["thresholds"][
                str(threshold)
            ] = metrics

        fold_reports.append(
            fold_report
        )

    if not all_predictions:

        raise ValueError(
            "No valid walk-forward folds."
        )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    predictions_df = predictions_df.sort_values(
        "time"
    ).reset_index(drop=True)

    # ======================================
    # COMBINED RESULTS
    # ======================================

    print(
        "\n========== COMBINED WALK FORWARD =========="
    )

    combined_report = {}

    for threshold in THRESHOLDS:

        metrics = evaluate(
            predictions_df,
            threshold
        )

        print(
            "THRESHOLD:", threshold,
            "| SIGNALS:", metrics["signals"],
            "| WINS:", metrics["wins"],
            "| WIN RATE:", metrics["win_rate"],
            "| NET R:", metrics["net_r"],
            "| PF:", metrics["profit_factor"],
            "| DD:", metrics["max_drawdown_r"],
            "| COVERAGE:", metrics["coverage"]
        )

        combined_report[
            str(threshold)
        ] = metrics

    # ======================================
    # DIRECTION + THRESHOLD
    # ======================================

    print(
        "\n========== BUY / SELL COMBINED =========="
    )

    direction_report = {}

    for direction in ["BUY", "SELL"]:

        part = predictions_df[
            predictions_df["direction"] == direction
        ]

        direction_report[direction] = {}

        print("\n", direction)

        for threshold in THRESHOLDS:

            metrics = evaluate(
                part,
                threshold
            )

            print(
                threshold,
                "| Signals:", metrics["signals"],
                "| Win rate:", metrics["win_rate"],
                "| Net R:", metrics["net_r"],
                "| PF:", metrics["profit_factor"],
                "| DD:", metrics["max_drawdown_r"]
            )

            direction_report[direction][
                str(threshold)
            ] = metrics

    # ======================================
    # FINAL MODEL
    # ======================================

    # مدل نهایی فقط روی DEVELOPMENT آموزش می‌بیند.
    # داده OOS وارد مدل نهایی نمی‌شود.

    final_train = df[
        df["split"] == "DEVELOPMENT"
    ].copy()

    if len(final_train) < 100:

        raise ValueError(
            "Not enough development samples for final model."
        )

    X_final = final_train[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    final_medians = X_final.median()

    if final_medians.isna().any():

        raise ValueError(
            "Invalid feature medians."
        )

    X_final = X_final.fillna(
        final_medians
    )

    final_model = create_model()

    final_model.fit(
        X_final,
        final_train["target"].astype(int)
    )

    MODEL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "model": final_model,
            "features": FEATURES,
            "medians": final_medians.to_dict(),
            "version": "V9"
        },
        MODEL_FILE
    )

    # ======================================
    # SAVE RESULTS
    # ======================================

    RESULT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions_df.to_csv(
        RESULT_FILE,
        index=False
    )

    report = {
        "version": "V9",
        "total_samples": int(total),
        "folds": fold_reports,
        "combined_thresholds": combined_report,
        "combined_directions": direction_report,
        "cost_r": COST_R,
        "warning": (
            "Experimental validation only. "
            "Binary labels assume +1R win and -1R loss. "
            "No live trading approval."
        )
    }

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n========== SAVED ==========")

    print("MODEL:", MODEL_FILE)
    print("PREDICTIONS:", RESULT_FILE)
    print("REPORT:", REPORT_FILE)

    print("\nGOLD AI V9 COMPLETED.")


if __name__ == "__main__":

    main()
