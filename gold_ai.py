

import requests
import pandas as pd
from datetime import datetime, timezone

BASE_URL = "https://biquote.io/api/XAUUSD/ohlc"

# تنظیمات مدیریت ریسک آزمایشی
ATR_PERIOD = 14
STOP_ATR_MULTIPLIER = 1.5
RISK_REWARD = 2.0

# حداکثر عمر مجاز آخرین کندل بسته‌شده
MAX_AGE_MINUTES = {
    "4h": 480,
    "1h": 120,
    "15m": 40
}


def get_analysis(interval):
    response = requests.get(
        BASE_URL,
        params={"interval": interval, "limit": 120},
        timeout=30
    )
    response.raise_for_status()

    data = response.json()
    candles = [
        c for c in data["bars"]
        if not c.get("isOpen", False)
    ]

    if len(candles) < 60:
        raise ValueError(f"Not enough closed candles: {interval}")

    df = pd.DataFrame(candles)

    required = ["openTime", "high", "low", "close"]
    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    df["openTime"] = pd.to_datetime(
        df["openTime"], utc=True, errors="coerce"
    )

    for column in ["high", "low", "close"]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(subset=required)
    df = df.sort_values("openTime").reset_index(drop=True)

    if len(df) < 60:
        raise ValueError(f"Not enough valid candles: {interval}")

    now = datetime.now(timezone.utc)
    last_time = df.iloc[-1]["openTime"]
    age_minutes = (now - last_time.to_pydatetime()).total_seconds() / 60

    if age_minutes < -2 or age_minutes > MAX_AGE_MINUTES[interval]:
        raise ValueError(
            f"Stale candle data: {interval}, age={age_minutes:.1f} minutes"
        )

    close = df["close"]

    df["EMA20"] = close.ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = close.ewm(
        span=50, adjust=False
    ).mean()

    # RSI 14
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # ATR 14
    previous_close = close.shift(1)

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - previous_close).abs()
    tr3 = (df["low"] - previous_close).abs()

    true_range = pd.concat(
        [tr1, tr2, tr3], axis=1
    ).max(axis=1)

    df["ATR"] = true_range.ewm(
        alpha=1/ATR_PERIOD,
        adjust=False,
        min_periods=ATR_PERIOD
    ).mean()

    last = df.iloc[-1]

    if pd.isna(last["RSI"]) or pd.isna(last["ATR"]):
        raise ValueError(f"Indicators not ready: {interval}")

    return last


def main():
    print("========== GOLD AI PRO ==========")
    print("UTC:", datetime.now(timezone.utc).isoformat())

    h4 = get_analysis("4h")
    h1 = get_analysis("1h")
    m15 = get_analysis("15m")
    print("4H candle time:", h4["openTime"])
    print("1H candle time:", h1["openTime"])
    print("15M candle time:", m15["openTime"])
    buy = (
        h4["close"] > h4["EMA20"] > h4["EMA50"]
        and h1["close"] > h1["EMA20"] > h1["EMA50"]
        and m15["close"] > m15["EMA20"] > m15["EMA50"]
        and 50 < m15["RSI"] < 70
    )

    sell = (
        h4["close"] < h4["EMA20"] < h4["EMA50"]
        and h1["close"] < h1["EMA20"] < h1["EMA50"]
        and m15["close"] < m15["EMA20"] < m15["EMA50"]
        and 30 < m15["RSI"] < 50
    )

    print("\n--- MARKET ANALYSIS ---")
    print("4H close:", round(float(h4["close"]), 3))
    print("1H close:", round(float(h1["close"]), 3))
    print("15m close:", round(float(m15["close"]), 3))
    print("15m RSI:", round(float(m15["RSI"]), 2))
    print("15m ATR:", round(float(m15["ATR"]), 3))

    print("\n--- DECISION ---")

    if buy:
        decision = "BUY"
    elif sell:
        decision = "SELL"
    else:
        decision = "NO TRADE"

    print("DECISION:", decision)

    if decision == "NO TRADE":
        print("No valid trading setup.")
        print("No entry, stop loss or take profit.")
    else:
        # قیمت مرجع آخرین کندل بسته‌شده ۱۵ دقیقه‌ای
        entry = float(m15["close"])

        # فاصله حد ضرر بر اساس ATR
        risk_distance = float(m15["ATR"]) * STOP_ATR_MULTIPLIER

        if risk_distance <= 0:
            raise ValueError("Invalid risk distance")

        reward_distance = risk_distance * RISK_REWARD

        if decision == "BUY":
            stop_loss = entry - risk_distance
            take_profit = entry + reward_distance
        else:
            stop_loss = entry + risk_distance
            take_profit = entry - reward_distance

        print("\n--- EXPERIMENTAL TRADE PLAN ---")
        print("Direction:", decision)
        print("ENTRY REFERENCE:", round(entry, 3))
        print("STOP LOSS:", round(stop_loss, 3))
        print("TAKE PROFIT:", round(take_profit, 3))
        print("RISK DISTANCE:", round(risk_distance, 3))
        print("REWARD DISTANCE:", round(reward_distance, 3))
        print("RISK / REWARD: 1 : 2")

        print("\nIMPORTANT:")
        print("Entry is based on the last closed 15m candle.")
        print("It is NOT a live executable price.")
        print("Compare with HivaEx before any decision.")

    print("\nExperimental system only.")
    print("Do not use these signals for real trading.")


if __name__ == "__main__":
    main()
