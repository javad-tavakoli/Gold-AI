
import os
import requests
import pandas as pd
from datetime import datetime, timezone

API_URL = "https://biquote.io/api/XAUUSD/ohlc"

TIMEFRAMES = {
    "15m": "15m",
    "1h": "1h",
    "4h": "4h"
}

DATA_DIR = "data"


def collect_timeframe(name, interval):

    print(f"\nCollecting {name} candles...")

    response = requests.get(
        API_URL,
        params={
            "interval": interval,
            "limit": 1000
        },
        timeout=40
    )

    response.raise_for_status()

    result = response.json()

    if not isinstance(result, dict):
        raise ValueError("Unexpected API response")

    bars = result.get("bars", [])

    if not bars:
        raise ValueError(f"No bars received for {name}")

    df = pd.DataFrame(bars)

    required = [
        "openTime",
        "open",
        "high",
        "low",
        "close"
    ]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing field: {col}")

    # Keep completed candles only
    if "isOpen" in df.columns:
        df = df[df["isOpen"] == False].copy()

    df["openTime"] = pd.to_datetime(
        df["openTime"],
        utc=True,
        errors="coerce"
    )

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if "tickVolume" not in df.columns:
        df["tickVolume"] = 0

    df["tickVolume"] = pd.to_numeric(
        df["tickVolume"],
        errors="coerce"
    ).fillna(0)

    df = df.dropna(
        subset=[
            "openTime",
            "open",
            "high",
            "low",
            "close"
        ]
    )

    df = df[
        [
            "openTime",
            "open",
            "high",
            "low",
            "close",
            "tickVolume"
        ]
    ]

    df = df.sort_values("openTime")

    os.makedirs(DATA_DIR, exist_ok=True)

    filename = os.path.join(
        DATA_DIR,
        f"XAUUSD_{name}.csv"
    )

    if os.path.exists(filename):

        old = pd.read_csv(filename)

        old["openTime"] = pd.to_datetime(
            old["openTime"],
            utc=True,
            errors="coerce"
        )

        combined = pd.concat(
            [old, df],
            ignore_index=True
        )

    else:
        combined = df.copy()

    combined = combined.dropna(
        subset=["openTime"]
    )

    combined = combined.drop_duplicates(
        subset=["openTime"],
        keep="last"
    )

    combined = combined.sort_values(
        "openTime"
    ).reset_index(drop=True)

    combined.to_csv(
        filename,
        index=False
    )

    print("Saved:", filename)
    print("New candles received:", len(df))
    print("Total unique candles:", len(combined))
    print("Latest candle:", combined["openTime"].iloc[-1])


def main():

    print("========== GOLD AI HISTORY COLLECTOR ==========")

    print(
        "UTC:",
        datetime.now(timezone.utc).isoformat()
    )

    for name, interval in TIMEFRAMES.items():

        try:
            collect_timeframe(name, interval)

        except Exception as error:
            print(f"ERROR in {name}: {error}")
            raise

    print("\nHISTORY COLLECTION COMPLETED")


if __name__ == "__main__":
    main()
