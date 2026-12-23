
import pandas as pd
from pathlib import Path

SOURCE_DIR = Path("download")
OUTPUT_DIR = Path("data")

FILES = {
    "15m": "XAUUSD_15m.csv",
    "1h": "XAUUSD_1h.csv",
    "4h": "XAUUSD_4h.csv",
}

REQUIRED = ["timestamp", "open", "high", "low", "close"]


def prepare_file(timeframe, filename):

    source = SOURCE_DIR / filename

    if not source.exists():
        raise FileNotFoundError(f"Missing file: {source}")

    df = pd.read_csv(source)

    for column in REQUIRED:
        if column not in df.columns:
            raise ValueError(
                f"{filename}: missing column {column}"
            )

    # Dukascopy timestamp is Unix time in seconds.
    df["openTime"] = pd.to_datetime(
        pd.to_numeric(df["timestamp"], errors="coerce"),
        unit="ms",
        utc=True
    )

    for column in ["open", "high", "low", "close"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if "volume" in df.columns:
        df["tickVolume"] = pd.to_numeric(
            df["volume"],
            errors="coerce"
        ).fillna(0)
    else:
        df["tickVolume"] = 0

    df = df.dropna(
        subset=[
            "openTime",
            "open",
            "high",
            "low",
            "close"
        ]
    )

    # Remove invalid price rows.
    df = df[
        (df["high"] >= df["low"]) &
        (df["high"] >= df["open"]) &
        (df["high"] >= df["close"]) &
        (df["low"] <= df["open"]) &
        (df["low"] <= df["close"])
    ]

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

    df = df.drop_duplicates(
        subset=["openTime"],
        keep="last"
    )

    df = df.sort_values("openTime").reset_index(drop=True)

    OUTPUT_DIR.mkdir(exist_ok=True)

    output = OUTPUT_DIR / f"XAUUSD_{timeframe}.csv"

    df.to_csv(output, index=False)

    print("\nTIMEFRAME:", timeframe)
    print("ROWS:", len(df))
    print("FIRST:", df["openTime"].iloc[0])
    print("LAST:", df["openTime"].iloc[-1])
    print("SAVED:", output)


def main():

    print("========== DUKASCOPY DATA PREPARATION ==========")

    for timeframe, filename in FILES.items():
        prepare_file(timeframe, filename)

    print("\nDATA PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
