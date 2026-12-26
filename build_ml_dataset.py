
import pandas as pd
import numpy as np
from pathlib import Path

from opportunity_engine import (
    load_data,
    add_indicators,
    add_market_context,
    detect_signal,
    TIMEFRAMES,
    STOP_ATR
)

# ==========================================
# GOLD AI V9 - LEAKAGE-AWARE DATASET
# ==========================================

HORIZON = 16
TARGET_R = 1.0
DEVELOPMENT_RATIO = 0.70

OUTPUT_FILE = Path("data/gold_ai_ml_dataset.csv")

EXPECTED_GAP = pd.Timedelta(minutes=15)


# ==========================================
# PREPARE DATA
# ==========================================

def prepare_data():

    print("Loading historical data...")

    df = add_indicators(load_data("15m"))

    df["openTime"] = pd.to_datetime(
        df["openTime"],
        utc=True
    )

    df["decision_time"] = (
        df["openTime"] + TIMEFRAMES["15m"]
    )

    df = add_market_context(df)

    df = df.sort_values(
        "openTime"
    ).drop_duplicates(
        "openTime"
    ).reset_index(drop=True)

    return df


# ==========================================
# FEATURES
# ==========================================

def make_features(df, i, signal):

    row = df.iloc[i]

    atr = float(row["atr"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    direction = signal["direction"]

    sign = 1 if direction == "BUY" else -1

    body = abs(row["close"] - row["open"])

    candle_range = max(
        row["high"] - row["low"],
        1e-9
    )

    upper_wick = (
        row["high"] - max(row["open"], row["close"])
    )

    lower_wick = (
        min(row["open"], row["close"]) - row["low"]
    )

    features = {

        "direction": direction,

        "score": float(signal["score"]),

        "atr": atr,

        "body_atr": body / atr,

        "range_atr": candle_range / atr,

        "upper_wick_ratio": upper_wick / candle_range,

        "lower_wick_ratio": lower_wick / candle_range,

        "ema20_distance": (
            row["close"] - row["ema20"]
        ) / atr,

        "ema_gap": (
            row["ema20"] - row["ema50"]
        ) / atr,

        "return_1": (
            row["close"] - df.iloc[i - 1]["close"]
        ) / atr,

        "return_4": (
            row["close"] - df.iloc[i - 4]["close"]
        ) / atr,

        "return_8": (
            row["close"] - df.iloc[i - 8]["close"]
        ) / atr,

        "range_8": (
            df.iloc[i - 8:i]["high"].max()
            - df.iloc[i - 8:i]["low"].min()
        ) / atr,

        "range_16": (
            df.iloc[i - 16:i]["high"].max()
            - df.iloc[i - 16:i]["low"].min()
        ) / atr,

        "trend_1h": {
            "DOWN": -1,
            "NEUTRAL": 0,
            "UP": 1
        }.get(row["trend_1h"], 0),

        "trend_4h": {
            "DOWN": -1,
            "NEUTRAL": 0,
            "UP": 1
        }.get(row["trend_4h"], 0),

        "direction_value": sign
    }

    numeric_values = [
        value
        for value in features.values()
        if isinstance(value, (int, float, np.integer, np.floating))
    ]

    if not np.all(np.isfinite(numeric_values)):
        return None

    return features


# ==========================================
# FUTURE TRADE EVALUATION
# ==========================================

def evaluate_future(df, i, direction):

    entry_index = i + 1

    if entry_index >= len(df):
        return None, None, "INVALID"

    last_index = entry_index + HORIZON - 1

    if last_index >= len(df):
        return None, None, "INVALID"

    # بررسی پیوستگی کندل‌ها در محدوده معامله
    # هر فاصله غیر از 15 دقیقه، نمونه را نامعتبر می‌کند.

    for j in range(i + 1, last_index + 1):

        gap = (
            df.iloc[j]["openTime"]
            - df.iloc[j - 1]["openTime"]
        )

        if gap != EXPECTED_GAP:
            return None, None, "INVALID"

    entry = float(df.iloc[entry_index]["open"])

    atr = float(df.iloc[i]["atr"])

    if not np.isfinite(atr) or atr <= 0:
        return None, None, "INVALID"

    risk = STOP_ATR * atr

    if direction == "BUY":

        stop = entry - risk
        target = entry + risk * TARGET_R

    else:

        stop = entry + risk
        target = entry - risk * TARGET_R

    for j in range(entry_index, last_index + 1):

        row = df.iloc[j]

        if direction == "BUY":

            stop_hit = row["low"] <= stop
            target_hit = row["high"] >= target

        else:

            stop_hit = row["high"] >= stop
            target_hit = row["low"] <= target

        # اگر حد ضرر و هدف در یک کندل لمس شوند،
        # حالت محافظه‌کارانه یعنی ضرر ثبت می‌شود.

        candle_close_time = (
            row["openTime"] + TIMEFRAMES["15m"]
        )

        if stop_hit:

            return (
                0,
                candle_close_time,
                "STOP"
            )

        if target_hit:

            return (
                1,
                candle_close_time,
                "TARGET"
            )

    # معامله در محدوده زمانی بررسی‌شده
    # نه به حد ضرر رسیده و نه به هدف.

    end_time = (
        df.iloc[last_index]["openTime"]
        + TIMEFRAMES["15m"]
    )

    return (
        None,
        end_time,
        "UNRESOLVED"
    )


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n========== GOLD AI V9 DATASET ==========")

    df = prepare_data()

    total_candles = len(df)

    split_index = int(
        total_candles * DEVELOPMENT_RATIO
    )

    split_time = df.iloc[split_index]["openTime"]

    print("TOTAL CANDLES:", total_candles)

    print("SPLIT TIME:", split_time)

    # ======================================
    # GAP ANALYSIS
    # ======================================

    gaps = df["openTime"].diff().dropna()

    abnormal_gaps = gaps[
        gaps != EXPECTED_GAP
    ]

    print("\n========== GAP REPORT ==========")

    print("EXPECTED CANDLE GAP:", EXPECTED_GAP)

    print("ABNORMAL GAPS:", len(abnormal_gaps))

    if len(abnormal_gaps):

        print("WARNING: Missing or irregular candles detected.")

        print("LARGEST GAP:", gaps.max())

    # ======================================
    # LABEL COUNTERS
    # ======================================

    counts = {
        "WIN": 0,
        "LOSS": 0,
        "UNRESOLVED": 0,
        "INVALID": 0
    }

    records = []

    last_index = total_candles - HORIZON - 2

    # ======================================
    # BUILD SAMPLES
    # ======================================

    for i in range(20, last_index + 1):

        signal = detect_signal(df, i)

        if signal is None:
            continue

        if signal.get("setup") != "TREND":
            continue

        direction = signal.get("direction")

        if direction not in ["BUY", "SELL"]:
            continue

        features = make_features(
            df,
            i,
            signal
        )

        if features is None:

            counts["INVALID"] += 1

            continue

        label, label_end_time, outcome = evaluate_future(
            df,
            i,
            direction
        )

        # ==================================
        # CORRECT LABEL COUNTING
        # ==================================

        if outcome == "STOP":

            counts["LOSS"] += 1

        elif outcome == "TARGET":

            counts["WIN"] += 1

        elif outcome == "UNRESOLVED":

            counts["UNRESOLVED"] += 1

        else:

            counts["INVALID"] += 1

            continue

        # نمونه حل‌نشده وارد آموزش نمی‌شود.

        if label is None:
            continue

        decision_time = df.iloc[i]["decision_time"]

        split = (
            "DEVELOPMENT"
            if i < split_index
            else "OUT_OF_SAMPLE"
        )

        # جلوگیری از ورود برچسب توسعه
        # به محدوده آزمون

        if (
            split == "DEVELOPMENT"
            and label_end_time >= split_time
        ):

            continue

        record = {

            "time": decision_time,

            "label_end_time": label_end_time,

            "split": split,

            **features,

            "target": label
        }

        records.append(record)

    # ======================================
    # SAVE DATASET
    # ======================================

    result = pd.DataFrame(records)

    if result.empty:

        raise ValueError(
            "No valid dataset samples found."
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result = result.sort_values(
        "time"
    ).reset_index(drop=True)

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ======================================
    # LABEL SUMMARY
    # ======================================

    print("\n========== LABEL SUMMARY ==========")

    print("WINS:", counts["WIN"])

    print("LOSSES:", counts["LOSS"])

    print("UNRESOLVED:", counts["UNRESOLVED"])

    print("INVALID:", counts["INVALID"])

    # ======================================
    # FINAL DATASET REPORT
    # ======================================

    print("\n========== FINAL DATASET ==========")

    print("TOTAL SAMPLES:", len(result))

    for split_name in ["DEVELOPMENT", "OUT_OF_SAMPLE"]:

        part = result[
            result["split"] == split_name
        ]

        print("\n", split_name)

        print("SAMPLES:", len(part))

        print(
            "WINS:",
            int(part["target"].sum())
        )

        print(
            "LOSSES:",
            int((part["target"] == 0).sum())
        )

        if len(part):

            print(
                "WIN RATE:",
                round(part["target"].mean() * 100, 2),
                "%"
            )

        for direction in ["BUY", "SELL"]:

            sub = part[
                part["direction"] == direction
            ]

            if len(sub):

                print(
                    direction,
                    "| Samples:", len(sub),
                    "| Wins:", int(sub["target"].sum())
                )

    print("\nSAVED:", OUTPUT_FILE)

    print("\nV9 DATASET BUILD COMPLETED.")


if __name__ == "__main__":

    main()
