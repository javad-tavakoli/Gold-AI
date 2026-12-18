
import os
import pandas as pd

DATA_DIR = "data"

TIMEFRAMES = {
    "15m": 15,
    "1h": 60,
    "4h": 240
}

# شکاف‌های بزرگ‌تر از این مقدار جداگانه گزارش می‌شوند.
LONG_GAP_MINUTES = {
    "15m": 60,
    "1h": 240,
    "4h": 960
}


def analyze_file(name, expected_minutes):

    print("\n" + "=" * 55)
    print("TIMEFRAME:", name)
    print("=" * 55)

    filename = os.path.join(
        DATA_DIR,
        f"XAUUSD_{name}.csv"
    )

    if not os.path.exists(filename):
        print("FILE NOT FOUND:", filename)
        return

    df = pd.read_csv(filename)

    df["openTime"] = pd.to_datetime(
        df["openTime"],
        utc=True,
        errors="coerce"
    )

    df = df.dropna(subset=["openTime"])
    df = df.drop_duplicates(subset=["openTime"])
    df = df.sort_values("openTime").reset_index(drop=True)

    if len(df) < 2:
        print("Not enough candles.")
        return

    gaps = (
        df["openTime"].diff().dt.total_seconds() / 60
    )

    short_count = 0
    long_count = 0

    print("\n--- GAP REPORT ---")

    for i in range(1, len(df)):

        gap = gaps.iloc[i]

        if gap <= expected_minutes:
            continue

        previous_time = df["openTime"].iloc[i - 1]
        next_time = df["openTime"].iloc[i]

        estimated_missing = max(
            0,
            round(gap / expected_minutes) - 1
        )

        if gap >= LONG_GAP_MINUTES[name]:
            category = "LONG GAP"
            long_count += 1
        else:
            category = "SHORT GAP"
            short_count += 1

        print("\nCategory:", category)
        print("Previous candle:", previous_time)
        print("Next candle:", next_time)
        print("Gap minutes:", gap)
        print("Estimated missing candles:", estimated_missing)

    print("\n--- SUMMARY ---")
    print("Total candles:", len(df))
    print("Short gaps:", short_count)
    print("Long gaps:", long_count)
    print("Oldest candle:", df["openTime"].iloc[0])
    print("Latest candle:", df["openTime"].iloc[-1])

    print("\nAnalysis completed.")


def main():

    print("========== GOLD AI GAP ANALYZER V2 ==========")

    for name, minutes in TIMEFRAMES.items():
        analyze_file(name, minutes)

    print("\n========== ALL ANALYSES COMPLETED ==========")


if __name__ == "__main__":
    main()
