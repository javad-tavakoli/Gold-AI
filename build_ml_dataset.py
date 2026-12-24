
import pandas as pd
import numpy as np

from opportunity_engine import (
    load_data,
    add_indicators,
    add_market_context,
    detect_signal,
    TIMEFRAMES,
    STOP_ATR
)

# ==========================================
# GOLD AI V7 - ML DATASET BUILDER
# ==========================================

HORIZON = 16
TARGET_R = 1.0
DEVELOPMENT_RATIO = 0.70

OUTPUT_FILE = "data/gold_ai_ml_dataset.csv"


def prepare_data():

    print("Loading historical data...")

    df = add_indicators(load_data("15m"))

    df["decision_time"] = (
        df["openTime"] + TIMEFRAMES["15m"]
    )

    df = add_market_context(df)

    df = df.sort_values(
        "openTime"
    ).reset_index(drop=True)

    return df


def make_features(df, i, signal):

    row = df.iloc[i]

    atr = float(row["atr"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    direction = signal["direction"]

    sign = 1 if direction == "BUY" else -1

    body = abs(row["close"] - row["open"])

    candle_range = max(
        row["high"] - row["low"], 1e-9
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
            row["close"] - df.iloc[i-1]["close"]
        ) / atr,

        "return_4": (
            row["close"] - df.iloc[i-4]["close"]
        ) / atr,

        "return_8": (
            row["close"] - df.iloc[i-8]["close"]
        ) / atr,

        "range_8": (
            df.iloc[i-8:i]["high"].max()
            - df.iloc[i-8:i]["low"].min()
        ) / atr,

        "range_16": (
            df.iloc[i-16:i]["high"].max()
            - df.iloc[i-16:i]["low"].min()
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

    return features


def evaluate_future(df, i, direction):

    entry_index = i + 1

    entry = float(df.iloc[entry_index]["open"])

    atr = float(df.iloc[i]["atr"])

    risk = STOP_ATR * atr

    if direction == "BUY":

        stop = entry - risk
        target = entry + risk * TARGET_R

    else:

        stop = entry + risk
        target = entry - risk * TARGET_R

    last_index = entry_index + HORIZON - 1

    for j in range(entry_index, last_index + 1):

        row = df.iloc[j]

        if direction == "BUY":

            stop_hit = row["low"] <= stop
            target_hit = row["high"] >= target

        else:

            stop_hit = row["high"] >= stop
            target_hit = row["low"] <= target

        # محافظه‌کارانه:
        # اگر هر دو در یک کندل لمس شوند، ضرر ثبت می‌شود.

        if stop_hit:
            return 0

        if target_hit:
            return 1

    # معاملات بدون برخورد به هدف یا حد ضرر
    # فعلاً از آموزش حذف می‌شوند.

    return None


def main():

    print("\n========== GOLD AI V7 ==========")

    df = prepare_data()

    total_candles = len(df)

    split_index = int(
        total_candles * DEVELOPMENT_RATIO
    )

    print("TOTAL CANDLES:", total_candles)

    print("SPLIT TIME:", df.iloc[split_index]["openTime"])

    records = []

    last_index = total_candles - HORIZON - 2

    for i in range(20, last_index + 1):

        signal = detect_signal(df, i)

        if signal is None:
            continue

        if signal.get("setup") != "TREND":
            continue

        direction = signal.get("direction")

        if direction not in ["BUY", "SELL"]:
            continue

        # ویژگی‌ها فقط از اطلاعات زمان سیگنال

        features = make_features(df, i, signal)

        if features is None:
            continue

        # دوره توسعه نباید به بخش آزمون وارد شود.

        if i < split_index:

            if i + HORIZON >= split_index:
                continue

            split = "DEVELOPMENT"

        else:

            split = "OUT_OF_SAMPLE"

        label = evaluate_future(
            df, i, direction
        )

        if label is None:
            continue

        record = {

            "time": df.iloc[i]["decision_time"],

            "split": split,

            **features,

            "target": label
        }

        records.append(record)

    result = pd.DataFrame(records)

    if result.empty:

        print("ERROR: No training samples found.")
        return

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n========== DATASET SUMMARY ==========")

    print("TOTAL SAMPLES:", len(result))

    for split in ["DEVELOPMENT", "OUT_OF_SAMPLE"]:

        part = result[result["split"] == split]

        print("\n", split)

        print("SAMPLES:", len(part))

        print("WIN LABELS:", int((part["target"] == 1).sum()))

        print("LOSS LABELS:", int((part["target"] == 0).sum()))

        if len(part):

            print(
                "WIN LABEL RATE:",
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
                    "| Win labels:",
                    int(sub["target"].sum())
                )

    print("\nSAVED:", OUTPUT_FILE)

    print("\nDataset building completed.")


if __name__ == "__main__":

    main()
