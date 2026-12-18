
import pandas as pd
import numpy as np
import os

DATA_DIR = "data"

TIMEFRAMES = ["15m", "1h", "4h"]

LEFT_BARS = 3
RIGHT_BARS = 3
ATR_PERIOD = 14
RETEST_BARS = 8
BREAKOUT_LOOKBACK = 12


def load_data(timeframe):
    path = os.path.join(DATA_DIR, f"XAUUSD_{timeframe}.csv")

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


def add_atr(df):
    df = df.copy()

    previous_close = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["atr"] = tr.ewm(
        alpha=1 / ATR_PERIOD,
        adjust=False,
        min_periods=ATR_PERIOD
    ).mean()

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

        if (
            high == high_window.max()
            and (high_window == high).sum() == 1
        ):
            df.loc[i, "swing_high"] = high

        if (
            low == low_window.min()
            and (low_window == low).sum() == 1
        ):
            df.loc[i, "swing_low"] = low

    return df


def analyze_structure(df):
    highs = df.dropna(subset=["swing_high"])
    lows = df.dropna(subset=["swing_low"])

    if len(highs) < 2 or len(lows) < 2:
        return "UNKNOWN", None, None

    previous_high = float(highs["swing_high"].iloc[-2])
    latest_high = float(highs["swing_high"].iloc[-1])

    previous_low = float(lows["swing_low"].iloc[-2])
    latest_low = float(lows["swing_low"].iloc[-1])

    if latest_high > previous_high and latest_low > previous_low:
        structure = "UPTREND"

    elif latest_high < previous_high and latest_low < previous_low:
        structure = "DOWNTREND"

    else:
        structure = "RANGE"

    return structure, previous_high, previous_low


def detect_pullback(df, structure, previous_high, previous_low):

    result = {
        "bos": "NONE",
        "choch": "NONE",
        "pullback": "NONE",
        "entry_confirmation": "NO"
    }

    if previous_high is None or previous_low is None:
        return result

    if len(df) < max(ATR_PERIOD, BREAKOUT_LOOKBACK) + RETEST_BARS:
        return result

    tolerance = float(df["atr"].iloc[-1]) * 0.25

    if not np.isfinite(tolerance) or tolerance <= 0:
        return result

    # بررسی شکست و پولبک نزولی
    start = max(1, len(df) - BREAKOUT_LOOKBACK)

    for i in range(start, len(df)):

        candle = df.iloc[i]
        previous_candle = df.iloc[i - 1]

        bearish_break = (
            previous_candle["close"] >= previous_low
            and candle["close"] < previous_low
        )

        if bearish_break:
            result["bos"] = "BEARISH"

            if structure == "UPTREND":
                result["choch"] = "BEARISH"

            end = min(i + RETEST_BARS + 1, len(df))

            for j in range(i + 1, end):
                retest = df.iloc[j]

                bearish_candle = retest["close"] < retest["open"]

                touched_level = (
                    retest["high"] >= previous_low - tolerance
                    and retest["high"] <= previous_low + tolerance
                )

                closed_below = retest["close"] < previous_low

                if touched_level and closed_below and bearish_candle:
                    result["pullback"] = "BEARISH_RETEST"
                    result["entry_confirmation"] = "SELL_CANDIDATE"
                    break

    # بررسی شکست و پولبک صعودی
    for i in range(start, len(df)):

        candle = df.iloc[i]
        previous_candle = df.iloc[i - 1]

        bullish_break = (
            previous_candle["close"] <= previous_high
            and candle["close"] > previous_high
        )

        if bullish_break:
            result["bos"] = "BULLISH"

            if structure == "DOWNTREND":
                result["choch"] = "BULLISH"

            end = min(i + RETEST_BARS + 1, len(df))

            for j in range(i + 1, end):
                retest = df.iloc[j]

                bullish_candle = retest["close"] > retest["open"]

                touched_level = (
                    retest["low"] <= previous_high + tolerance
                    and retest["low"] >= previous_high - tolerance
                )

                closed_above = retest["close"] > previous_high

                if touched_level and closed_above and bullish_candle:
                    result["pullback"] = "BULLISH_RETEST"
                    result["entry_confirmation"] = "BUY_CANDIDATE"
                    break

    return result


def analyze_timeframe(timeframe):

    print("\n" + "=" * 50)
    print("TIMEFRAME:", timeframe)
    print("=" * 50)

    df = load_data(timeframe)

    if df is None or len(df) < 60:
        print("NOT ENOUGH DATA")
        return

    df = add_atr(df)
    df = find_swings(df)

    structure, previous_high, previous_low = analyze_structure(df)

    result = detect_pullback(
        df, structure, previous_high, previous_low
    )

    print("STRUCTURE:", structure)
    print("PREVIOUS HIGH:", previous_high)
    print("PREVIOUS LOW:", previous_low)
    print("LATEST CLOSE:", round(float(df["close"].iloc[-1]), 3))

    for key, value in result.items():
        print(key.upper() + ":", value)

    print("LATEST ATR:", round(float(df["atr"].iloc[-1]), 3))


def main():

    print("\n========== GOLD AI PRICE ACTION V2 ==========")

    for timeframe in TIMEFRAMES:
        analyze_timeframe(timeframe)

    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
