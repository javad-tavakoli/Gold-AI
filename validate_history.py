
import os
import pandas as pd

DATA_DIR = "data"

TIMEFRAMES = {
    "15m": 15,
    "1h": 60,
    "4h": 240
}


def check_file(name, minutes):

    print("\n" + "=" * 45)
    print("CHECKING:", name)
    print("=" * 45)

    filename = os.path.join(
        DATA_DIR,
        f"XAUUSD_{name}.csv"
    )

    if not os.path.exists(filename):
        print("ERROR: File not found:", filename)
        return

    df = pd.read_csv(filename)

    required = [
        "openTime",
        "open",
        "high",
        "low",
        "close"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        print("Missing columns:", missing)
        return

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

    print("Total rows:", len(df))

    invalid = df[required].isna().any(axis=1).sum()
    print("Invalid rows:", invalid)

    duplicates = df["openTime"].duplicated().sum()
    print("Duplicate candles:", duplicates)

    df = df.dropna(subset=required)
    df = df.sort_values("openTime").reset_index(drop=True)

    bad_prices = (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) |
        (df["high"] < df["close"]) |
        (df["low"] > df["open"]) |
        (df["low"] > df["close"]) |
        (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    ).sum()

    print("Invalid price candles:", bad_prices)

    if len(df) > 1:

        gaps = df["openTime"].diff().dt.total_seconds() / 60

        missing_intervals = (
            (gaps > minutes) &
            gaps.notna()
        ).sum()

        print("Time gaps:", missing_intervals)

        print(
            "Largest gap (minutes):",
            gaps.max()
        )

    if not df.empty:
        print("Oldest candle:", df["openTime"].iloc[0])
        print("Latest candle:", df["openTime"].iloc[-1])

    print("CHECK COMPLETED")


def main():

    print("========== GOLD AI DATA VALIDATION ==========")

    for name, minutes in TIMEFRAMES.items():
        check_file(name, minutes)

    print("\n========== ALL CHECKS COMPLETED ==========")


if __name__ == "__main__":
    main()
