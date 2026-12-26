
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from opportunity_engine import (
    load_data,
    add_indicators,
    add_market_context,
    detect_signal,
    STOP_ATR,
    TIMEFRAMES
)

# ==========================================
# GOLD AI SIGNAL V1
# ML + PRICE ACTION + MULTI TIMEFRAME
# ==========================================

MODEL_FILE = Path("models/gold_ai_v9_model.joblib")

THRESHOLD = 0.60
MIN_SCORE = 75
TARGET_R = 1.0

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


def load_model():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_FILE}"
        )

    saved = joblib.load(MODEL_FILE)

    if saved.get("version") != "V9":
        raise ValueError("Unexpected model version.")

    if saved.get("features") != FEATURES:
        raise ValueError("Model features do not match.")

    return saved


def prepare_market():

    df = add_indicators(load_data("15m"))

    df["decision_time"] = (
        df["openTime"] + TIMEFRAMES["15m"]
    )

    df = add_market_context(df)

    df = df.sort_values(
        "openTime"
    ).reset_index(drop=True)

    return df


def make_live_features(df, i, signal):

    row = df.iloc[i]

    atr = float(row["atr"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    direction = signal["direction"]

    sign = 1 if direction == "BUY" else -1

    body = abs(
        row["close"] - row["open"]
    )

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

    values = np.array(
        list(features.values()),
        dtype=float
    )

    if not np.isfinite(values).all():
        return None

    return pd.DataFrame(
        [[features[name] for name in FEATURES]],
        columns=FEATURES
    )


def calculate_levels(row, direction):

    entry = float(row["close"])
    atr = float(row["atr"])

    risk = STOP_ATR * atr

    if direction == "BUY":

        stop = entry - risk
        target = entry + risk * TARGET_R

    else:

        stop = entry + risk
        target = entry - risk * TARGET_R

    return entry, stop, target


def main():

    print("\n========== GOLD AI SIGNAL V1 ==========")

    saved = load_model()

    model = saved["model"]

    medians = pd.Series(
        saved["medians"]
    ).reindex(FEATURES)

    df = prepare_market()

    if len(df) < 60:
        raise ValueError("Not enough market candles.")

    i = len(df) - 1

    row = df.iloc[i]

    print("\nLATEST CLOSED 15M:", row["decision_time"])
    print("PRICE:", round(float(row["close"]), 3))
    print("4H TREND:", row["trend_4h"])
    print("1H TREND:", row["trend_1h"])

    signal = detect_signal(df, i)

    if signal is None:

        print("\nSIGNAL: WAIT")
        print("REASON: No qualified technical setup.")
        return

    if signal["setup"] != "TREND":

        print("\nSIGNAL: WAIT")
        print("REASON: Current ML model supports TREND only.")
        return

    if signal["score"] < MIN_SCORE:

        print("\nSIGNAL: WAIT")
        print("REASON: Technical score below minimum.")
        return

    X = make_live_features(
        df, i, signal
    )

    if X is None:

        print("\nSIGNAL: WAIT")
        print("REASON: Invalid model features.")
        return

    X = X.fillna(medians)

    probability = float(
        model.predict_proba(X)[0][
            list(model.classes_).index(1)
        ]
    )

    print("\nSETUP:", signal["setup"])
    print("DIRECTION:", signal["direction"])
    print("TECHNICAL SCORE:", signal["score"])
    print("ML PROBABILITY:", round(probability * 100, 2), "%")

    if probability < THRESHOLD:

        print("\nSIGNAL: WAIT")
        print("REASON: ML probability below threshold.")
        return

    entry, stop, target = calculate_levels(
        row,
        signal["direction"]
    )

    print("\n========== QUALIFIED SIGNAL ==========")

    print("SIGNAL:", signal["direction"])
    print("SETUP:", signal["setup"])
    print("ENTRY REFERENCE:", round(entry, 3))
    print("STOP LOSS:", round(stop, 3))
    print("TAKE PROFIT:", round(target, 3))
    print("RISK REWARD:", TARGET_R)
    print("ML PROBABILITY:", round(probability * 100, 2), "%")

    print("\nExperimental analysis only.")
    print("Compare all prices with HivaEx.")
    print("No automatic trade execution.")


if __name__ == "__main__":
    main()
