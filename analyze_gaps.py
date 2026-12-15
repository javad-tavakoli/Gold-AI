
import os
import pandas as pd

DATA_DIR = "data"

TIMEFRAMES = {
    "15m": 15,
    "1h": 60,
    "4h": 240
}


def analyze_file(name, expected_minutes):

    print("\n" + "=" * 50)
    print("TIMEFRAME:", name)
    print("=" * 50)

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

    gaps = df["openTime"].diff().dt.total_seconds() / 60

    found = False

    for i in range(1, len(df)):

        gap = gaps.iloc[i]

        if gap > expected_minutes:

            found = True

            previous_time = df["openTime"].iloc[i - 1]
            current_time = df["openTime"].iloc[i]

            missing_count = max(
                0,
                round(gap / expected_minutes) - 1
            )

            print("\nGAP FOUND")
            print("Previous candle:", previous_time)
            print("Next candle:", current_time)
            print("Gap minutes:", gap)
            print("Estimated missing candles:", missing_count)

    if not found:
        print("No gaps found.")

    print("\nAnalysis completed.")


def main():

    print("========== GOLD AI GAP ANALYZER ==========")

    for name, minutes in TIMEFRAMES.items():
        analyze_file(name, minutes)

    print("\n========== ALL ANALYSES COMPLETED ==========")


if __name__ == "__main__":
    main()
