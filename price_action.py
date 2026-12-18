
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")
TIMEFRAMES = ["4h", "1h", "15m"]

LEFT = 3
RIGHT = 3
ATR_PERIOD = 14
BREAKOUT_LOOKBACK = 12
RETEST_WINDOW = 4
RETEST_ATR_TOLERANCE = 0.30


def load_data(tf):
    path = DATA_DIR / f"XAUUSD_{tf}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)
    df["openTime"] = pd.to_datetime(df["openTime"], utc=True)

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[
        "openTime", "open", "high", "low", "close"
    ])
    df = df.sort_values("openTime")
    df = df.drop_duplicates("openTime")
    df = df.reset_index(drop=True)

    return df


def calculate_atr(df):
    previous_close = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    return tr.ewm(
        alpha=1 / ATR_PERIOD,
        adjust=False,
        min_periods=ATR_PERIOD
    ).mean()


def find_swings(df):
    highs = []
    lows = []

    for i in range(LEFT, len(df) - RIGHT):
        high = df.loc[i, "high"]
        low = df.loc[i, "low"]

        if high >= df.loc[
            i-LEFT:i+RIGHT, "high"
        ].max():
            highs.append((i, high))

        if low <= df.loc[
            i-LEFT:i+RIGHT, "low"
        ].min():
            lows.append((i, low))

    return highs, lows


def classify_structure(highs, lows):
    if len(highs) < 2 or len(lows) < 2:
        return "UNKNOWN"

    higher_high = highs[-1][1] > highs[-2][1]
    higher_low = lows[-1][1] > lows[-2][1]

    lower_high = highs[-1][1] < highs[-2][1]
    lower_low = lows[-1][1] < lows[-2][1]

    if higher_high and higher_low:
        return "UPTREND"

    if lower_high and lower_low:
        return "DOWNTREND"

    return "RANGE"


def analyze_timeframe(tf):
    df = load_data(tf)

    if len(df) < 60:
        return {
            "tf": tf,
            "structure": "INSUFFICIENT_DATA",
            "candidate": "NONE"
        }

    df["atr"] = calculate_atr(df)

    highs, lows = find_swings(df)

    structure = classify_structure(highs, lows)

    # Swing levels must be confirmed before the latest candle.
    confirmed_highs = [
        item for item in highs
        if item[0] <= len(df) - RIGHT - 2
    ]
    confirmed_lows = [
        item for item in lows
        if item[0] <= len(df) - RIGHT - 2
    ]

    result = {
        "tf": tf,
        "structure": structure,
        "bos": "NONE",
        "breakout_time": "NONE",
        "retest_time": "NONE",
        "candidate": "NONE",
        "latest_close": float(df.iloc[-1]["close"]),
        "atr": float(df.iloc[-1]["atr"])
    }

    if not confirmed_highs or not confirmed_lows:
        return result

    resistance = confirmed_highs[-1][1]
    support = confirmed_lows[-1][1]

    # Search for a recent breakout, then a later retest.
    start = max(1, len(df) - BREAKOUT_LOOKBACK - RETEST_WINDOW - 1)

    for i in range(start, len(df)):
        row = df.iloc[i]
        previous = df.iloc[i - 1]

        direction = None
        level = None

        if previous["close"] <= resistance and row["close"] > resistance:
            direction = "BULLISH"
            level = resistance

        elif previous["close"] >= support and row["close"] < support:
            direction = "BEARISH"
            level = support

        if direction is None:
            continue

        # A breakout must have enough room for a later retest.
        last_index = min(i + RETEST_WINDOW, len(df) - 1)

        for j in range(i + 1, last_index + 1):
            retest = df.iloc[j]
            atr = retest["atr"]

            if pd.isna(atr) or atr <= 0:
                continue

            tolerance = atr * RETEST_ATR_TOLERANCE

            if direction == "BULLISH":
                touched = retest["low"] <= level + tolerance
                held = retest["close"] > level
                candle_confirmed = retest["close"] > retest["open"]

            else:
                touched = retest["high"] >= level - tolerance
                held = retest["close"] < level
                candle_confirmed = retest["close"] < retest["open"]

            if touched and held and candle_confirmed:
                result["bos"] = direction
                result["breakout_time"] = str(row["openTime"])
                result["retest_time"] = str(retest["openTime"])

                # Candidate only if confirmation is the latest closed candle.
                if j == len(df) - 1:
                    result["candidate"] = (
                        "BUY_CANDIDATE"
                        if direction == "BULLISH"
                        else "SELL_CANDIDATE"
                    )
                else:
                    result["candidate"] = "STALE_RETEST"

                break

    return result


def main():
    print("\n========== GOLD AI PRICE ACTION V3 ==========")

    results = {}

    for tf in TIMEFRAMES:
        try:
            r = analyze_timeframe(tf)
            results[tf] = r

            print("\n" + "=" * 45)
            print("TIMEFRAME:", tf)
            print("STRUCTURE:", r["structure"])
            print("BOS:", r["bos"])
            print("BREAKOUT TIME:", r["breakout_time"])
            print("RETEST TIME:", r["retest_time"])
            print("CANDIDATE:", r["candidate"])
            print("LATEST CLOSE:", r["latest_close"])
            print("ATR:", r["atr"])

        except Exception as e:
            print("ERROR", tf, str(e))

    print("\n========== FINAL DECISION ==========")

    if len(results) != 3:
        print("DECISION: WAIT - DATA ERROR")
        return

    higher = results["4h"]
    middle = results["1h"]
    lower = results["15m"]

    buy_aligned = (
        higher["structure"] == "UPTREND"
        and middle["structure"] == "UPTREND"
        and lower["candidate"] == "BUY_CANDIDATE"
    )

    sell_aligned = (
        higher["structure"] == "DOWNTREND"
        and middle["structure"] == "DOWNTREND"
        and lower["candidate"] == "SELL_CANDIDATE"
    )

    if buy_aligned:
        print("DECISION: BUY_CANDIDATE")

    elif sell_aligned:
        print("DECISION: SELL_CANDIDATE")

    else:
        print("DECISION: WAIT - TIMEFRAME CONFLICT OR NO FRESH ENTRY")

    print("\nNo automatic trade execution.")
    print("Always compare price with HivaEx.")


if __name__ == "__main__":
    main()
