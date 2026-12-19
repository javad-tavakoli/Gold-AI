
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# GOLD AI - OPPORTUNITY ENGINE V2
# ==========================================

DATA_DIR = Path("data")

ATR_PERIOD = 14
EMA_FAST = 20
EMA_SLOW = 50

RANGE_LOOKBACK = 24
LEVEL_LOOKBACK = 20

MIN_SCORE_BY_SETUP = {
    "TREND": 75,
    "RANGE": 60,
    "BREAKOUT": 70
}

HIGH_SCORE = 85

STOP_ATR = 1.3
RISK_REWARD = 2.0
MAX_HOLD_BARS = 24
COOLDOWN_BARS = 4

TIMEFRAMES = {
    "4h": pd.Timedelta(hours=4),
    "1h": pd.Timedelta(hours=1),
    "15m": pd.Timedelta(minutes=15)
}


# ==========================================
# LOAD DATA
# ==========================================

def load_data(tf):

    path = DATA_DIR / f"XAUUSD_{tf}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    df["openTime"] = pd.to_datetime(
        df["openTime"], utc=True
    )

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    if "isOpen" in df.columns:
        df = df[
            df["isOpen"].astype(str).str.lower()
            .isin(["false", "0"])
        ]

    df = df.dropna(
        subset=["openTime", "open", "high", "low", "close"]
    )

    df = df.sort_values("openTime")
    df = df.drop_duplicates("openTime")
    df = df.reset_index(drop=True)

    return df


# ==========================================
# INDICATORS
# ==========================================

def add_indicators(df):

    df = df.copy()

    df["ema20"] = df["close"].ewm(
        span=EMA_FAST, adjust=False
    ).mean()

    df["ema50"] = df["close"].ewm(
        span=EMA_SLOW, adjust=False
    ).mean()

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

    df["body"] = (
        df["close"] - df["open"]
    ).abs()

    df["bullish"] = df["close"] > df["open"]
    df["bearish"] = df["close"] < df["open"]

    return df


# ==========================================
# HIGHER TIMEFRAME ANALYSIS
# ==========================================

def prepare_higher_timeframe(tf):

    df = add_indicators(load_data(tf))

    duration = TIMEFRAMES[tf]

    df["available_at"] = (
        df["openTime"] + duration
    )

    df["trend"] = np.where(
        (df["ema20"] > df["ema50"]) &
        (df["close"] > df["ema20"]),
        "UP",
        np.where(
            (df["ema20"] < df["ema50"]) &
            (df["close"] < df["ema20"]),
            "DOWN",
            "NEUTRAL"
        )
    )

    return df[
        ["available_at", "trend"]
    ].sort_values("available_at")


def add_market_context(df15):

    df = df15.copy()

    for tf in ["1h", "4h"]:

        higher = prepare_higher_timeframe(tf)

        df = pd.merge_asof(
            df.sort_values("decision_time"),
            higher,
            left_on="decision_time",
            right_on="available_at",
            direction="backward"
        )

        df = df.rename(
            columns={"trend": f"trend_{tf}"}
        )

        df = df.drop(columns=["available_at"])

    return df


# ==========================================
# OPPORTUNITY SCORING V2
# ==========================================

def score_opportunity(row, direction, setup):

    score = 0

    # Higher timeframe agreement
    if direction == "BUY":

        if row["trend_4h"] == "UP":
            score += 20

        if row["trend_1h"] == "UP":
            score += 20

    else:

        if row["trend_4h"] == "DOWN":
            score += 20

        if row["trend_1h"] == "DOWN":
            score += 20

    # Range confirmation
    if setup == "RANGE":

        if (
            row["trend_4h"] == "NEUTRAL"
            and row["trend_1h"] == "NEUTRAL"
        ):
            score += 15

    # Candle direction
    if direction == "BUY" and row["bullish"]:
        score += 15

    if direction == "SELL" and row["bearish"]:
        score += 15

    # Candle body strength
    if row["atr"] > 0:

        body_ratio = row["body"] / row["atr"]

        if body_ratio >= 0.35:
            score += 10

        if body_ratio >= 0.60:
            score += 5

    # Setup quality
    if setup == "TREND":
        score += 15

    elif setup == "RANGE":
        score += 25

    elif setup == "BREAKOUT":
        score += 20

    # Opposite higher timeframe penalty
    if direction == "BUY":

        if (
            row["trend_4h"] == "DOWN"
            and row["trend_1h"] == "DOWN"
        ):
            score -= 20

    else:

        if (
            row["trend_4h"] == "UP"
            and row["trend_1h"] == "UP"
        ):
            score -= 20

    return max(0, min(100, score))


# ==========================================
# SIGNAL DETECTION
# ==========================================

def detect_signal(df, i):

    row = df.iloc[i]

    if pd.isna(row["atr"]) or row["atr"] <= 0:
        return None

    if (
        pd.isna(row["trend_4h"])
        or pd.isna(row["trend_1h"])
    ):
        return None

    if i < max(LEVEL_LOOKBACK, RANGE_LOOKBACK) + 2:
        return None

    previous = df.iloc[i - 1]

    # Historical levels: previous candles only
    history = df.iloc[
        i - LEVEL_LOOKBACK:i
    ]

    resistance = history["high"].max()
    support = history["low"].min()

    range_history = df.iloc[
        i - RANGE_LOOKBACK:i
    ]

    range_high = range_history["high"].max()
    range_low = range_history["low"].min()

    atr = row["atr"]

    range_size = range_high - range_low

    is_range = (
        range_size <= 5.0 * atr
        and range_size >= 1.5 * atr
        and row["trend_4h"] == "NEUTRAL"
        and row["trend_1h"] == "NEUTRAL"
    )

    candidates = []

    # TREND BUY
    if (
        row["trend_4h"] == "UP"
        and row["trend_1h"] == "UP"
        and row["low"] <= row["ema20"] + 0.20 * atr
        and row["close"] > row["ema20"]
        and row["bullish"]
    ):
        candidates.append(("BUY", "TREND"))

    # TREND SELL
    if (
        row["trend_4h"] == "DOWN"
        and row["trend_1h"] == "DOWN"
        and row["high"] >= row["ema20"] - 0.20 * atr
        and row["close"] < row["ema20"]
        and row["bearish"]
    ):
        candidates.append(("SELL", "TREND"))

    # RANGE BUY
    if (
        is_range
        and row["low"] <= range_low + 0.20 * atr
        and row["bullish"]
        and row["close"] > range_low
    ):
        candidates.append(("BUY", "RANGE"))

    # RANGE SELL
    if (
        is_range
        and row["high"] >= range_high - 0.20 * atr
        and row["bearish"]
        and row["close"] < range_high
    ):
        candidates.append(("SELL", "RANGE"))

    # BREAKOUT BUY
    if (
        row["close"] > resistance
        and previous["close"] <= resistance
        and row["bullish"]
        and row["trend_4h"] == "UP"
    ):
        candidates.append(("BUY", "BREAKOUT"))

    # BREAKOUT SELL
    if (
        row["close"] < support
        and previous["close"] >= support
        and row["bearish"]
        and row["trend_4h"] == "DOWN"
    ):
        candidates.append(("SELL", "BREAKOUT"))

    if not candidates:
        return None

    best = None

    for direction, setup in candidates:

        score = score_opportunity(
            row, direction, setup
        )

        if best is None or score > best["score"]:

            best = {
                "direction": direction,
                "setup": setup,
                "score": score
            }

    required_score = MIN_SCORE_BY_SETUP[
        best["setup"]
    ]

    if best["score"] < required_score:
        return None

    return best


# ==========================================
# TRADE EVALUATION
# ==========================================

def evaluate_trade(df, index, signal):

    entry_index = index + 1

    if entry_index >= len(df):
        return None

    entry_row = df.iloc[entry_index]

    entry = float(entry_row["open"])
    atr = float(df.iloc[index]["atr"])

    if signal["direction"] == "BUY":

        sl = entry - STOP_ATR * atr

        tp = entry + (
            entry - sl
        ) * RISK_REWARD

    else:

        sl = entry + STOP_ATR * atr

        tp = entry - (
            sl - entry
        ) * RISK_REWARD

    result = "OPEN"
    exit_price = None
    exit_time = None

    last_index = min(
        entry_index + MAX_HOLD_BARS - 1,
        len(df) - 1
    )

    for j in range(entry_index, last_index + 1):

        candle = df.iloc[j]

        if signal["direction"] == "BUY":

            stop_hit = candle["low"] <= sl
            target_hit = candle["high"] >= tp

        else:

            stop_hit = candle["high"] >= sl
            target_hit = candle["low"] <= tp

        # Conservative: stop first
        if stop_hit:

            result = "LOSS"
            exit_price = sl
            exit_time = candle["openTime"]
            break

        if target_hit:

            result = "WIN"
            exit_price = tp
            exit_time = candle["openTime"]
            break

    if result == "OPEN":

        candle = df.iloc[last_index]

        exit_price = float(candle["close"])
        exit_time = candle["openTime"]

        if signal["direction"] == "BUY":
            result = (
                "WIN" if exit_price > entry
                else "LOSS" if exit_price < entry
                else "BREAKEVEN"
            )

        else:
            result = (
                "WIN" if exit_price < entry
                else "LOSS" if exit_price > entry
                else "BREAKEVEN"
            )

    return {
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "result": result,
        "exit": exit_price,
        "exit_time": exit_time
    }


# ==========================================
# MAIN
# ==========================================

def main():

    print(
        "\n========== GOLD AI OPPORTUNITY ENGINE V2 =========="
    )

    df = add_indicators(load_data("15m"))

    df["decision_time"] = (
        df["openTime"] + TIMEFRAMES["15m"]
    )

    df = add_market_context(df)

    signals = []

    last_signal_index = -COOLDOWN_BARS - 1

    for i in range(len(df) - 1):

        if i - last_signal_index <= COOLDOWN_BARS:
            continue

        signal = detect_signal(df, i)

        if signal is None:
            continue

        trade = evaluate_trade(df, i, signal)

        if trade is None:
            continue

        item = {
            "time": df.iloc[i]["decision_time"],
            "direction": signal["direction"],
            "setup": signal["setup"],
            "score": signal["score"],
            "entry": trade["entry"],
            "sl": trade["sl"],
            "tp": trade["tp"],
            "result": trade["result"],
            "exit": trade["exit"]
        }

        signals.append(item)
        last_signal_index = i

    print("\n========== HISTORICAL OPPORTUNITIES ==========")

    if not signals:
        print("No qualified opportunities found.")

    for s in signals:

        print("\n--------------------------------")
        print("TIME:", s["time"])
        print("DIRECTION:", s["direction"])
        print("SETUP:", s["setup"])
        print("QUALITY SCORE:", s["score"])
        print("ENTRY:", round(s["entry"], 3))
        print("STOP LOSS:", round(s["sl"], 3))
        print("TAKE PROFIT:", round(s["tp"], 3))
        print("RESULT:", s["result"])
        print("EXIT:", round(s["exit"], 3))

    wins = sum(
        s["result"] == "WIN" for s in signals
    )

    losses = sum(
        s["result"] == "LOSS" for s in signals
    )

    breakeven = sum(
        s["result"] == "BREAKEVEN" for s in signals
    )

    print("\n========== SUMMARY ==========")
    print("TOTAL SIGNALS:", len(signals))
    print("WINS:", wins)
    print("LOSSES:", losses)
    print("BREAKEVEN:", breakeven)

    if wins + losses + breakeven:

        print(
            "WIN RATE:",
            round(
                100 * wins / (wins + losses + breakeven),
                2
            ),
            "%"
        )

    print("\n========== BY DIRECTION ==========")

    for direction in ["BUY", "SELL"]:

        part = [
            s for s in signals
            if s["direction"] == direction
        ]

        print(
            direction,
            "| Trades:", len(part),
            "| Wins:", sum(
                s["result"] == "WIN" for s in part
            ),
            "| Losses:", sum(
                s["result"] == "LOSS" for s in part
            )
        )

    print("\n========== BY SETUP ==========")

    for setup in ["TREND", "RANGE", "BREAKOUT"]:

        part = [
            s for s in signals
            if s["setup"] == setup
        ]

        print(
            setup,
            "| Trades:", len(part),
            "| Wins:", sum(
                s["result"] == "WIN" for s in part
            ),
            "| Losses:", sum(
                s["result"] == "LOSS" for s in part
            )
        )

    print("\n========== LATEST MARKET ==========")

    latest = df.iloc[-1]

    print("LATEST CLOSED 15M:", latest["decision_time"])
    print("LATEST PRICE:", latest["close"])
    print("4H TREND:", latest["trend_4h"])
    print("1H TREND:", latest["trend_1h"])

    current_signal = detect_signal(
        df, len(df) - 1
    )

    if current_signal:

        print(
            "LATEST SIGNAL:",
            current_signal["direction"]
        )

        print("SETUP:", current_signal["setup"])
        print("SCORE:", current_signal["score"])

    else:

        print("LATEST SIGNAL: WAIT")

    print("\nExperimental analysis only.")
    print("Compare all prices with HivaEx.")
    print("No automatic trade execution.")


if __name__ == "__main__":
    main()
