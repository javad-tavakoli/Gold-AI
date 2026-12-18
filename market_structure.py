
import pandas as pd
import numpy as np
import os

DATA_DIR = "data"

TIMEFRAMES = ["15m", "1h", "4h"]

# تعداد کندل‌های اطراف برای شناسایی سقف و کف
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

    required = ["openTime", "high", "low", "close"]

    if any(col not in df.columns for col in required):
        print("INVALID DATA:", timeframe)
        return None

    df["openTime"] = pd.to_datetime(
        df["openTime"], utc=True, errors="coerce"
    )

    for col in ["high", "low", "close"]:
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

        current_high = df["high"].iloc[i]
        current_low = df["low"].iloc[i]

        if current_high == high_window.max():
            if (high_window == current_high).sum() == 1:
                df.loc[i, "swing_high"] = current_high

        if current_low == low_window.min():
            if (low_window == current_low).sum() == 1:
                df.loc[i, "swing_low"] = current_low

    return df


def analyze_structure(df):
    highs = df.dropna(subset=["swing_high"]).tail(2)
    lows = df.dropna(subset=["swing_low"]).tail(2)

    if len(highs) < 2 or len(lows) < 2:
        return "INSUFFICIENT DATA"

    previous_high, latest_high = highs["swing_high"].values
    previous_low, latest_low = lows["swing_low"].values

    higher_high = latest_high > previous_high
    higher_low = latest_low > previous_low

    lower_high = latest_high < previous_high
    lower_low = latest_low < previous_low

    if higher_high and higher_low:
        return "UPTREND"

    if lower_high and lower_low:
        return "DOWNTREND"

    return "RANGE / TRANSITION"


def analyze_timeframe(timeframe):
    print("\n" + "=" * 45)
    print("TIMEFRAME:", timeframe)
    print("=" * 45)

    df = load_data(timeframe)

    if df is None or len(df) < 30:
        print("NOT ENOUGH DATA")
        return

    df = find_swings(df)

    trend = analyze_structure(df)

    print("Market Structure:", trend)

    highs = df.dropna(subset=["swing_high"]).tail(3)
    lows = df.dropna(subset=["swing_low"]).tail(3)

    print("\nRecent Swing Highs:")
    print(highs[["openTime", "swing_high"]].to_string(index=False))

    print("\nRecent Swing Lows:")
    print(lows[["openTime", "swing_low"]].to_string(index=False))

    print("\nLatest Close:", df["close"].iloc[-1])


def main():
    print("\n========== GOLD AI MARKET STRUCTURE ==========")

    for timeframe in TIMEFRAMES:
        analyze_timeframe(timeframe)

    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
