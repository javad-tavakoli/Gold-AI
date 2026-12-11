
import requests
import pandas as pd
import json
import os
from datetime import datetime, timezone, date

# ================= SETTINGS =================

API_URL = "https://biquote.io/api/XAUUSD/ohlc"

INTERVALS = {
    "4h": 240,
    "1h": 60,
    "15m": 15
}

ATR_MULTIPLIER = 1.5
MAX_ALERTS_PER_DAY = 2
STATE_FILE = "gold_ai_state.json"

# ==============================================


def get_candles(interval):
    params = {
        "interval": INTERVALS[interval],
        "limit": 120
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=30
    )
    response.raise_for_status()

    data = response.json()

    # Find candle list in API response
    if isinstance(data, list):
        candles = data
    elif isinstance(data, dict):
        candles = None

        for key in ["data", "result", "candles", "ohlc"]:
            if isinstance(data.get(key), list):
                candles = data[key]
                break

        if candles is None:
            raise ValueError("Candle list not found in API response")
    else:
        raise ValueError("Unexpected API response")

    df = pd.DataFrame(candles)

    required = ["openTime", "open", "high", "low", "close"]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    # Keep closed candles only
    if "isOpen" in df.columns:
        df = df[df["isOpen"] == False]

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df.sort_values("openTime").reset_index(drop=True)

    if len(df) < 60:
        raise ValueError(f"Not enough closed candles for {interval}")

    return df


def calculate_indicators(df):
    df = df.copy()

    df["EMA20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    change = df["close"].diff()

    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, 0.000001)

    df["RSI"] = 100 - (100 / (1 + rs))

    previous_close = df["close"].shift(1)

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - previous_close).abs()
    tr3 = (df["low"] - previous_close).abs()

    true_range = pd.concat(
        [tr1, tr2, tr3], axis=1
    ).max(axis=1)

    df["ATR"] = true_range.ewm(
        alpha=1/14, adjust=False
    ).mean()

    return df


def get_trend(row):
    if row["close"] > row["EMA20"] > row["EMA50"]:
        return "UP"

    if row["close"] < row["EMA20"] < row["EMA50"]:
        return "DOWN"

    return "NEUTRAL"


def load_state():
    today = str(date.today())

    if not os.path.exists(STATE_FILE):
        return {"date": today, "alerts": 0, "last_signal": ""}

    try:
        with open(STATE_FILE, "r") as f:
            state = json.load(f)

        if state.get("date") != today:
            return {
                "date": today,
                "alerts": 0,
                "last_signal": ""
            }

        return state

    except Exception:
        return {"date": today, "alerts": 0, "last_signal": ""}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def analyze():
    print("\n========== GOLD AI PRO ==========")
    print("UTC:", datetime.now(timezone.utc))

    # Download market data
    data4h = calculate_indicators(get_candles("4h"))
    data1h = calculate_indicators(get_candles("1h"))
    data15 = calculate_indicators(get_candles("15m"))

    h4 = data4h.iloc[-1]
    h1 = data1h.iloc[-1]
    current = data15.iloc[-1]
    previous = data15.iloc[-2]

    trend4h = get_trend(h4)
    trend1h = get_trend(h1)

    entry = float(current["close"])
    atr = float(current["ATR"])
    rsi = float(current["RSI"])

    # Support and resistance from earlier candles
    previous_candles = data15.iloc[-21:-1]

    support = float(previous_candles["low"].min())
    resistance = float(previous_candles["high"].max())

    bullish = (
        current["close"] > current["open"]
        and current["close"] > previous["close"]
    )

    bearish = (
        current["close"] < current["open"]
        and current["close"] < previous["close"]
    )

    # Breakout conditions
    buy_breakout = (
        entry > resistance
        and previous["close"] <= resistance
        and bullish
    )

    sell_breakout = (
        entry < support
        and previous["close"] >= support
        and bearish
    )

    # Support / resistance rejection conditions
    buy_rejection = (
        current["low"] <= support + atr * 0.25
        and entry > support
        and bullish
    )

    sell_rejection = (
        current["high"] >= resistance - atr * 0.25
        and entry < resistance
        and bearish
    )

    decision = "WAIT"
    method = ""
    stop = None
    tp1 = None
    tp2 = None

    # BUY setup
    if (
        trend4h == "UP"
        and trend1h == "UP"
        and 50 <= rsi <= 68
        and (buy_breakout or buy_rejection)
    ):
        decision = "BUY"

        method = (
            "BREAKOUT" if buy_breakout
            else "SUPPORT REJECTION"
        )

        stop = min(
            entry - atr * ATR_MULTIPLIER,
            support - atr * 0.2
        )

        risk = entry - stop

        tp1 = entry + risk * 1.5
        tp2 = entry + risk * 2.5

    # SELL setup
    elif (
        trend4h == "DOWN"
        and trend1h == "DOWN"
        and 32 <= rsi <= 50
        and (sell_breakout or sell_rejection)
    ):
        decision = "SELL"

        method = (
            "BREAKOUT" if sell_breakout
            else "RESISTANCE REJECTION"
        )

        stop = max(
            entry + atr * ATR_MULTIPLIER,
            resistance + atr * 0.2
        )

        risk = stop - entry

        tp1 = entry - risk * 1.5
        tp2 = entry - risk * 2.5

    # Display analysis
    print("\n--- MARKET ANALYSIS ---")
    print("4H Trend:", trend4h)
    print("1H Trend:", trend1h)
    print("15M RSI:", round(rsi, 2))
    print("15M ATR:", round(atr, 3))
    print("Support:", round(support, 3))
    print("Resistance:", round(resistance, 3))
    print("Entry reference:", round(entry, 3))

    print("\nDECISION:", decision)

    if decision == "WAIT":
        print("No confirmed entry. Waiting for better conditions.")
        return

    print("Method:", method)
    print("Entry:", round(entry, 3))
    print("Stop Loss:", round(stop, 3))
    print("Take Profit 1:", round(tp1, 3))
    print("Take Profit 2:", round(tp2, 3))

    # Daily alert limit
    state = load_state()

    signal_id = (
        decision + "_" + method + "_" +
        str(current["openTime"])
    )

    if signal_id == state.get("last_signal"):
        print("\nDuplicate signal. Alert skipped.")
        return

    if state["alerts"] >= MAX_ALERTS_PER_DAY:
        print("\nDaily alert limit reached.")
        return

    state["alerts"] += 1
    state["last_signal"] = signal_id
    save_state(state)

    print("\n<=== GOLD AI SIGNAL ===>")
    print("SIGNAL:", decision)
    print("METHOD:", method)
    print("ENTRY:", round(entry, 3))
    print("STOP:", round(stop, 3))
    print("TP1:", round(tp1, 3))
    print("TP2:", round(tp2, 3))
    print("Alerts today:", state["alerts"])


if __name__ == "__main__":
    try:
        analyze()
    except Exception as e:
        print("\nGOLD AI ERROR:", str(e))
