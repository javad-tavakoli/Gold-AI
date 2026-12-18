
import pandas as pd
import numpy as np
import os

DATA_DIR = "data"

TIMEFRAMES = {
    "15m": 15,
    "1h": 60,
    "4h": 240
}

LEFT_BARS = 3
RIGHT_BARS = 3


def load_data(timeframe):
    path = os.path.join(
        DATA_DIR, f"XAUUSD_{timeframe}.csv"
    )

    if not os.path.exists(path):
        print("FILE NOT FOUND:", path)
        return None

    df = pd.read_csv(path)

    required = ["openTime", "open", "high", "low", "close"]

    if any(col not in df.columns for col in required):
        print("INVALID DATA:", timeframe)
        return None

    df["openTime"] = pd.to_datetime(
        df["openTime"], utc=True, errors="coerce"
    )

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required)
    df = df.drop_duplicates("openTime")
    df = df.sort_values("openTime").reset_index(drop=True)

    return df


def find_swings(df):
    df = df.copy()

    df["swing_high"] = np.nan
    df["swing_low"] = np.nan

    for i in range(LEFT_BARS, len(df) - RIGHT_BARS):

        high_window = df["high"].iloc[
            i - LEFT_BARS:i + RIGHT_BARS + 1
        ]

        low_window = df["low"].iloc[
            i - LEFT_BARS:i + RIGHT_BARS + 1
        ]

        high = df["high"].iloc[i]
        low = df["low"].iloc[i]

        if high == high_window.max() and (high_window == high).sum() == 1:
            df.loc[i, "swing_high"] = high

        if low == low_window.min() and (low_window == low).sum() == 1:
            df.loc[i, "swing_low"] = low

    return df


def analyze_price_action(df):
    df = find_swings(df)

    highs = df.dropna(subset=["swing_high"])
    lows = df.dropna(subset=["swing_low"])

    if len(highs) < 2 or len(lows) < 2:
        return {
            "structure": "UNKNOWN",
            "bos": "NONE",
            "choch": "NONE",
            "pullback": "UNKNOWN"
        }

    previous_high = highs["swing_high"].iloc[-2]
    previous_low = lows["swing_low"].iloc[-2]

    latest_close = float(df["close"].iloc[-1])

    latest_high = float(highs["swing_high"].iloc[-1])
    latest_low = float(lows["swing_low"].iloc[-1])

    higher_high = latest_high > previous_high
    higher_low = latest_low > previous_low

    lower_high = latest_high < previous_high
    lower_low = latest_low < previous_low

    if higher_high and higher_low:
        structure = "UPTREND"
    elif lower_high and lower_low:
        structure = "DOWNTREND"
    else:
        structure = "RANGE"

    bos = "NONE"
    choch = "NONE"

    if latest_close > previous_high:
        bos = "BULLISH"

        if structure == "DOWNTREND":
            choch = "BULLISH"

    elif latest_close < previous_low:
        bos = "BEARISH"

        if structure == "UPTREND":
            choch = "BEARISH"

    pullback = "UNKNOWN"

    if structure == "UPTREND" and latest_close < latest_high:
        pullback = "POSSIBLE_BULLISH_PULLBACK"

    elif structure == "DOWNTREND" and latest_close > latest_low:
        pullback = "POSSIBLE_BEARISH_PULLBACK"

    return {
        "structure": structure,
        "bos": bos,
        "choch": choch,
        "pullback": pullback,
        "previous_high": round(float(previous_high), 3),
        "previous_low": round(float(previous_low), 3),
        "latest_high": round(latest_high, 3),
        "latest_low": round(latest_low, 3),
        "latest_close": round(latest_close, 3)
    }


def main():
    print("\n========== GOLD AI PRICE ACTION ==========")

    for timeframe in TIMEFRAMES:

        print("\n" + "=" * 45)
        print("TIMEFRAME:", timeframe)
        print("=" * 45)

        df = load_data(timeframe)

        if df is None or len(df) < 30:
            print("NOT ENOUGH DATA")
            continue

        result = analyze_price_action(df)

        for key, value in result.items():
            print(f"{key.upper()}: {value}")

    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
