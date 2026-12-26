
import pandas as pd
import numpy as np
from pathlib import Path

from opportunity_engine import (
    load_data,
    add_indicators,
    STOP_ATR,
    TIMEFRAMES
)

# ==========================================
# GOLD AI V11 - COST SENSITIVITY BACKTEST
# ==========================================

PREDICTIONS_FILE = Path(
    "data/gold_ai_v9_predictions.csv"
)

OUTPUT_FILE = Path(
    "data/gold_ai_v11_backtest.csv"
)

THRESHOLD = 0.60
TARGET_R = 1.0
HORIZON = 16

# سناریوهای آزمایشی هزینه برای هر معامله
COST_SCENARIOS = [0.0, 0.05, 0.10, 0.15]

EXPECTED_GAP = pd.Timedelta(minutes=15)


# ==========================================
# LOAD CANDLES
# ==========================================

def load_candles():

    print("Loading historical candles...")

    df = add_indicators(
        load_data("15m")
    )

    df["openTime"] = pd.to_datetime(
        df["openTime"],
        utc=True
    )

    df = (
        df.sort_values("openTime")
        .drop_duplicates("openTime")
        .reset_index(drop=True)
    )

    df["decision_time"] = (
        df["openTime"] + TIMEFRAMES["15m"]
    )

    return df


# ==========================================
# LOAD PREDICTIONS
# ==========================================

def load_predictions():

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Missing file: {PREDICTIONS_FILE}"
        )

    pred = pd.read_csv(PREDICTIONS_FILE)

    required = [
        "time",
        "direction",
        "probability",
        "fold"
    ]

    for col in required:
        if col not in pred.columns:
            raise ValueError(
                f"Missing prediction column: {col}"
            )

    pred["time"] = pd.to_datetime(
        pred["time"],
        utc=True
    )

    pred["probability"] = pd.to_numeric(
        pred["probability"],
        errors="coerce"
    )

    pred = pred.dropna(
        subset=["time", "probability", "fold"]
    )

    pred = pred[
        pred["direction"].isin(["BUY", "SELL"])
    ]

    pred = pred[
        pred["probability"] >= THRESHOLD
    ]

    return (
        pred.sort_values("time")
        .reset_index(drop=True)
    )


# ==========================================
# SIMULATE ONE TRADE
# ==========================================

def simulate_trade(df, index, direction):

    entry_index = index + 1

    last_index = entry_index + HORIZON - 1

    if last_index >= len(df):
        return None

    entry_candle = df.iloc[entry_index]

    # کندل ورود باید دقیقاً ۱۵ دقیقه بعد باشد
    gap = (
        entry_candle["openTime"]
        - df.iloc[index]["openTime"]
    )

    if gap != EXPECTED_GAP:
        return None

    entry = float(entry_candle["open"])

    atr = float(df.iloc[index]["atr"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    risk = STOP_ATR * atr

    if direction == "BUY":

        stop = entry - risk
        target = entry + risk * TARGET_R

    else:

        stop = entry + risk
        target = entry - risk * TARGET_R

    exit_price = None
    exit_time = None
    exit_reason = None
    exit_index = None

    for j in range(
        entry_index,
        last_index + 1
    ):

        candle = df.iloc[j]

        # بررسی پیوستگی داده تا زمان خروج
        if j > entry_index:

            gap = (
                candle["openTime"]
                - df.iloc[j - 1]["openTime"]
            )

            if gap != EXPECTED_GAP:
                return None

        if direction == "BUY":

            stop_hit = candle["low"] <= stop
            target_hit = candle["high"] >= target

        else:

            stop_hit = candle["high"] >= stop
            target_hit = candle["low"] <= target

        # در برخورد هم‌زمان، حد ضرر مقدم است
        if stop_hit:

            exit_price = stop
            exit_reason = "STOP"

        elif target_hit:

            exit_price = target
            exit_reason = "TARGET"

        if exit_reason is not None:

            exit_time = (
                candle["openTime"]
                + TIMEFRAMES["15m"]
            )

            exit_index = j
            break

    # خروج زمانی
    if exit_price is None:

        last_candle = df.iloc[last_index]

        exit_price = float(last_candle["close"])

        exit_time = (
            last_candle["openTime"]
            + TIMEFRAMES["15m"]
        )

        exit_reason = "TIME_EXIT"
        exit_index = last_index

    if direction == "BUY":

        gross_r = (
            exit_price - entry
        ) / risk

    else:

        gross_r = (
            entry - exit_price
        ) / risk

    return {
        "entry_time": entry_candle["openTime"],
        "exit_time": exit_time,
        "direction": direction,
        "entry": entry,
        "stop": stop,
        "target": target,
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "gross_r": gross_r,
        "exit_index": exit_index
    }


# ==========================================
# SELECT NON-OVERLAPPING TRADES
# ==========================================

def build_trades(df, predictions):

    print("\nSelecting signals...")

    index_map = {
        timestamp: i
        for i, timestamp in enumerate(
            df["decision_time"]
        )
    }

    trades = []

    last_exit_index = -1

    skipped_overlap = 0
    skipped_missing = 0
    skipped_invalid = 0

    for _, signal in predictions.iterrows():

        signal_time = signal["time"]

        if signal_time not in index_map:

            skipped_missing += 1
            continue

        index = index_map[signal_time]

        entry_index = index + 1

        if entry_index >= len(df):

            skipped_invalid += 1
            continue

        if entry_index <= last_exit_index:

            skipped_overlap += 1
            continue

        trade = simulate_trade(
            df,
            index,
            signal["direction"]
        )

        if trade is None:

            skipped_invalid += 1
            continue

        trade["signal_time"] = signal_time

        trade["probability"] = float(
            signal["probability"]
        )

        trade["fold"] = int(signal["fold"])

        trades.append(trade)

        # استفاده از زمان خروج واقعی
        last_exit_index = trade["exit_index"]

    print("SELECTED TRADES:", len(trades))
    print("SKIPPED OVERLAP:", skipped_overlap)
    print("SKIPPED MISSING:", skipped_missing)
    print("SKIPPED INVALID:", skipped_invalid)

    return pd.DataFrame(trades)


# ==========================================
# PERFORMANCE REPORT
# ==========================================

def performance_report(part, title):

    print("\n------------------------------")
    print(title)
    print("------------------------------")

    if len(part) == 0:

        print("NO TRADES")
        return {}

    returns = part["net_r"].to_numpy(dtype=float)

    wins = int((returns > 0).sum())
    losses = int((returns < 0).sum())
    breakeven = int((returns == 0).sum())

    win_rate = wins / len(part) * 100

    gross_profit = returns[returns > 0].sum()

    gross_loss = abs(
        returns[returns < 0].sum()
    )

    pf = (
        gross_profit / gross_loss
        if gross_loss > 0
        else None
    )

    equity = np.cumsum(returns)

    peak = np.maximum.accumulate(
        np.maximum(equity, 0)
    )

    drawdown = peak - equity

    max_dd = float(drawdown.max())

    net_r = float(returns.sum())

    print("TRADES:", len(part))
    print("WINS:", wins)
    print("LOSSES:", losses)
    print("BREAKEVEN:", breakeven)

    print(
        "WIN RATE:",
        round(win_rate, 2),
        "%"
    )

    print("NET R:", round(net_r, 2))

    print(
        "AVERAGE R:",
        round(float(returns.mean()), 3)
    )

    print(
        "MAX DRAWDOWN R:",
        round(max_dd, 2)
    )

    print(
        "PROFIT FACTOR:",
        round(float(pf), 3)
        if pf is not None
        else "N/A"
    )

    print(
        "EXIT REASONS:",
        part["exit_reason"].value_counts().to_dict()
    )

    return {
        "trades": int(len(part)),
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "win_rate": round(win_rate, 2),
        "net_r": round(net_r, 2),
        "average_r": round(float(returns.mean()), 4),
        "max_drawdown_r": round(max_dd, 2),
        "profit_factor": (
            round(float(pf), 3)
            if pf is not None
            else None
        )
    }


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n========== GOLD AI V11 ==========")

    print("THRESHOLD:", THRESHOLD)
    print("TARGET:", TARGET_R, "R")
    print("HORIZON:", HORIZON, "candles")
    print("COST SCENARIOS:", COST_SCENARIOS)

    df = load_candles()

    predictions = load_predictions()

    print("\nTOTAL CANDLES:", len(df))
    print(
        "QUALIFIED PREDICTIONS:",
        len(predictions)
    )

    trades = build_trades(
        df,
        predictions
    )

    if trades.empty:

        raise ValueError(
            "No trades were generated."
        )

    trades = (
        trades.sort_values("entry_time")
        .reset_index(drop=True)
    )

    # ستون‌های هزینه و سود خالص هر سناریو
    for cost in COST_SCENARIOS:

        cost_name = f"{cost:.2f}"

        trades[f"net_r_cost_{cost_name}"] = (
            trades["gross_r"] - cost
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    trades.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # گزارش هر سناریوی هزینه
    for cost in COST_SCENARIOS:

        cost_name = f"{cost:.2f}"

        trades["net_r"] = trades[
            f"net_r_cost_{cost_name}"
        ]

        print("\n")
        print("=" * 45)
        print("COST SCENARIO:", cost, "R PER TRADE")
        print("=" * 45)

        print("\n========== OVERALL ==========")

        performance_report(
            trades,
            "ALL TRADES"
        )

        print("\n========== BUY ==========")

        performance_report(
            trades[
                trades["direction"] == "BUY"
            ],
            "BUY TRADES"
        )

        print("\n========== SELL ==========")

        performance_report(
            trades[
                trades["direction"] == "SELL"
            ],
            "SELL TRADES"
        )

        print("\n========== BY FOLD ==========")

        for fold in sorted(
            trades["fold"].unique()
        ):

            part = trades[
                trades["fold"] == fold
            ]

            performance_report(
                part,
                f"FOLD {int(fold)}"
            )

    print("\nSAVED:", OUTPUT_FILE)

    print("\n========== V11 COMPLETED ==========")

    print(
        "WARNING: Cost scenarios are illustrative. "
        "They are not verified HivaEx trading costs."
    )


if __name__ == "__main__":

    main()
