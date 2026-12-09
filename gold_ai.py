
import requests
import pandas as pd
from datetime import datetime, timezone

URL = "https://biquote.io/api/XAUUSD/ohlc"

def get_analysis(interval):
    response = requests.get(
        URL,
        params={"interval": interval, "limit": 100},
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
    df = df.sort_values("openTime").reset_index(drop=True)

    close = df["close"].astype(float)

    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()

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

    return df.iloc[-1]

def main():
    print("========== GOLD AI ==========")
    print("UTC:", datetime.now(timezone.utc).isoformat())

    h4 = get_analysis("4h")
    h1 = get_analysis("1h")
    m15 = get_analysis("15m")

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

    print("4H:", round(h4["close"], 3))
    print("1H:", round(h1["close"], 3))
    print("15m:", round(m15["close"], 3))
    print("RSI:", round(m15["RSI"], 2))

    if buy:
        print("DECISION: BUY - آزمایشی")
    elif sell:
        print("DECISION: SELL - آزمایشی")
    else:
        print("DECISION: NO TRADE")

    print("آزمایشی است؛ برای معامله واقعی استفاده نکن.")

if __name__ == "__main__":
    main()
