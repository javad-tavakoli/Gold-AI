
import requests
import pandas as pd
from datetime import datetime, timezone, timedelta

URL = "https://biquote.io/api/XAUUSD/ohlc"

ATR_MULTIPLIER = 1.5
RISK_REWARD = 2.0
LOOKBACK = 20

INTERVAL_SETTINGS = {
    "4h": {"duration": 240, "max_delay": 250},
    "1h": {"duration": 60, "max_delay": 70},
    "15m": {"duration": 15, "max_delay": 25}
}


def get_analysis(interval):
    response = requests.get(
        URL,
        params={"interval": interval, "limit": 120},
        timeout=30
    )
    response.raise_for_status()

    data = response.json()

    candles = [
        c for c in data["bars"]
        if not c.get("isOpen", False)
    ]

    df = pd.DataFrame(candles)

    required = ["openTime", "open", "high", "low", "close"]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df["openTime"] = pd.to_datetime(
        df["openTime"], utc=True, errors="coerce"
    )

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(subset=required)
    df = df.sort_values("openTime").reset_index(drop=True)

    if len(df) < 60:
        raise ValueError(
            f"Not enough valid candles: {interval}"
        )

    # Check candle freshness
    now = datetime.now(timezone.utc)

    duration = INTERVAL_SETTINGS[interval]["duration"]
    max_delay = INTERVAL_SETTINGS[interval]["max_delay"]

    last_open = df.iloc[-1]["openTime"].to_pydatetime()

    candle_close_time = (
        last_open + timedelta(minutes=duration)
    )

    delay = (
        now - candle_close_time
    ).total_seconds() / 60

    if delay < -2 or delay > max_delay:
        raise ValueError(
            f"Stale data: {interval}, "
            f"delay={delay:.1f} minutes"
        )

    close = df["close"]

    # EMA 20 and EMA 50
    df["EMA20"] = close.ewm(
        span=20,
        adjust=False
    ).mean()

    df["EMA50"] = close.ewm(
        span=50,
        adjust=False
    ).mean()

    # RSI 14
    change = close.diff()

    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss

    df["RSI"] = 100 - (100 / (1 + rs))

    # ATR 14
    previous_close = close.shift(1)

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - previous_close).abs()
    tr3 = (df["low"] - previous_close).abs()

    true_range = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    df["ATR"] = true_range.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    last = df.iloc[-1]
    previous = df.iloc[-2]

    if pd.isna(last["RSI"]) or pd.isna(last["ATR"]):
        raise ValueError(
            f"Indicators unavailable: {interval}"
        )

    # Support and resistance from previous 20 candles
    history = df.iloc[-(LOOKBACK + 1):-1]

    support = float(history["low"].min())
    resistance = float(history["high"].max())

    return {
        "last": last,
        "previous": previous,
        "support": support,
        "resistance": resistance,
        "delay": delay
    }


def main():
    print("========== GOLD AI PRO ==========")

    print(
        "UTC:",
        datetime.now(timezone.utc).isoformat()
    )

    h4 = get_analysis("4h")
    h1 = get_analysis("1h")
    m15 = get_analysis("15m")

    a = h4["last"]
    b = h1["last"]
    c = m15["last"]

    prev = m15["previous"]

    print("\n--- CANDLE TIMES ---")

    print("4H:", a["openTime"])
    print("1H:", b["openTime"])
    print("15M:", c["openTime"])

    print("\n--- DATA AGE ---")

    print("4H delay:", round(h4["delay"], 1), "minutes")
    print("1H delay:", round(h1["delay"], 1), "minutes")
    print("15M delay:", round(m15["delay"], 1), "minutes")

    print("\n--- MARKET PRICES ---")

    print("4H:", round(float(a["close"]), 3))
    print("1H:", round(float(b["close"]), 3))
    print("15M:", round(float(c["close"]), 3))

    prices = [
        float(a["close"]),
        float(b["close"]),
        float(c["close"])
    ]

    if max(prices) - min(prices) < 0.001:
        print(
            "WARNING: All timeframe closing prices are identical."
        )

    print("\n--- INDICATORS ---")

    print("15M RSI:", round(float(c["RSI"]), 2))
    print("15M ATR:", round(float(c["ATR"]), 3))

    print(
        "Support:",
        round(m15["support"], 3)
    )

    print(
        "Resistance:",
        round(m15["resistance"], 3)
    )

    # Multi-timeframe trends
    up4 = (
        a["close"] > a["EMA20"] > a["EMA50"]
    )

    up1 = (
        b["close"] > b["EMA20"] > b["EMA50"]
    )

    up15 = (
        c["close"] > c["EMA20"] > c["EMA50"]
    )

    down4 = (
        a["close"] < a["EMA20"] < a["EMA50"]
    )

    down1 = (
        b["close"] < b["EMA20"] < b["EMA50"]
    )

    down15 = (
        c["close"] < c["EMA20"] < c["EMA50"]
    )

    # 15-minute candle confirmation
    bullish_candle = (
        c["close"] > c["open"]
        and c["close"] > prev["close"]
    )

    bearish_candle = (
        c["close"] < c["open"]
        and c["close"] < prev["close"]
    )

    entry = float(c["close"])
    atr = float(c["ATR"])

    risk_distance = atr * ATR_MULTIPLIER
    reward_distance = risk_distance * RISK_REWARD

    if risk_distance <= 0:
        raise ValueError("Invalid ATR risk distance")

    support = m15["support"]
    resistance = m15["resistance"]

    if resistance <= entry:
        room_up = float("inf")
    else:
        room_up = resistance - entry

    if support >= entry:
        room_down = float("inf")
    else:
        room_down = entry - support

    buy = (
        up4
        and up1
        and up15
        and 50 < c["RSI"] < 68
        and bullish_candle
        and room_up >= reward_distance
    )

    sell = (
        down4
        and down1
        and down15
        and 32 < c["RSI"] < 50
        and bearish_candle
        and room_down >= reward_distance
    )

    print("\n--- CONFIRMATION ---")

    print("4H uptrend:", up4)
    print("1H uptrend:", up1)
    print("15M uptrend:", up15)

    print("Bullish candle:", bullish_candle)
    print("Bearish candle:", bearish_candle)

    print("\n--- DECISION ---")

    if buy:
        decision = "BUY"

    elif sell:
        decision = "SELL"

    else:
        decision = "NO TRADE"

    print("DECISION:", decision)

    if decision == "NO TRADE":
        print("Conditions are not fully confirmed.")
        print("No entry, stop loss or take profit.")
        return

    if decision == "BUY":

        stop_loss = entry - risk_distance
        take_profit = entry + reward_distance

    else:

        stop_loss = entry + risk_distance
        take_profit = entry - reward_distance

    print("\n--- EXPERIMENTAL TRADE PLAN ---")

    print("Direction:", decision)

    print(
        "ENTRY REFERENCE:",
        round(entry, 3)
    )

    print(
        "STOP LOSS:",
        round(stop_loss, 3)
    )

    print(
        "TAKE PROFIT:",
        round(take_profit, 3)
    )

    print(
        "Risk distance:",
        round(risk_distance, 3)
    )

    print(
        "Reward distance:",
        round(reward_distance, 3)
    )

    print("Risk / Reward: 1 : 2")

    print("\nIMPORTANT:")

    print("Entry is the last closed 15m candle price.")
    print("It is not a live executable price.")
    print("Check HivaEx price and spread separately.")
    print("Experimental system only.")
    print("Do not use for real trading.")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nGOLD AI ERROR:")
        print(str(error))

        raise
