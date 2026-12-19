
import pandas as pd
import numpy as np

from opportunity_engine import (
    load_data,
    add_indicators,
    add_market_context,
    detect_signal,
    TIMEFRAMES,
    MAX_HOLD_BARS,
    STOP_ATR
)

# ==========================================
# GOLD AI BACKTEST PRO V3
# ==========================================

COST_PRICE = 0.0
OUTPUT_FILE = "backtest_pro_v3_results.csv"

TARGET_R = [0.5, 1.0, 1.5, 2.0]
PARTIAL_CLOSE = 0.25

POLICIES = [
    "FAST_BE",
    "CONFIRMED_BE"
]


def get_targets(direction, entry, risk):

    if direction == "BUY":
        return [
            entry + risk * r for r in TARGET_R
        ]

    return [
        entry - risk * r for r in TARGET_R
    ]


def favorable(direction, price, target):

    if direction == "BUY":
        return price >= target

    return price <= target


def calculate_r(direction, entry, exit_price, risk):

    if direction == "BUY":
        profit = exit_price - entry
    else:
        profit = entry - exit_price

    return (profit - COST_PRICE) / risk


def simulate_trade(df, signal_index, signal, policy):

    entry_index = signal_index + 1

    if entry_index >= len(df):
        return None

    entry_row = df.iloc[entry_index]

    entry = float(entry_row["open"])
    atr = float(df.iloc[signal_index]["atr"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    direction = signal["direction"]

    risk = STOP_ATR * atr

    if direction == "BUY":
        initial_sl = entry - risk
    else:
        initial_sl = entry + risk

    targets = get_targets(direction, entry, risk)

    current_sl = initial_sl

    remaining = 1.0
    realized_r = 0.0

    target_hits = [False, False, False, False]

    be_pending = False
    be_active = False

    exit_index = None
    exit_reason = "TIME_EXIT"

    last_index = min(
        entry_index + MAX_HOLD_BARS - 1,
        len(df) - 1
    )

    # No future candle available for full evaluation
    if entry_index + MAX_HOLD_BARS - 1 >= len(df):
        return None

    for j in range(entry_index, last_index + 1):

        candle = df.iloc[j]

        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])

        # Confirmed BE becomes active only
        # after the previous candle has closed.
        if be_pending and not be_active:

            current_sl = entry
            be_active = True
            be_pending = False

        # Stop check first: conservative OHLC handling
        if direction == "BUY":
            stop_hit = low <= current_sl
        else:
            stop_hit = high >= current_sl

        if stop_hit:

            realized_r += remaining * calculate_r(
                direction,
                entry,
                current_sl,
                risk
            )

            remaining = 0.0
            exit_index = j
            exit_reason = (
                "BREAKEVEN_STOP"
                if be_active else "STOP_LOSS"
            )
            break

        # Check targets in order
        for k, target in enumerate(targets):

            if target_hits[k]:
                continue

            if remaining <= 0:
                break

            if favorable(direction, high if direction == "BUY" else low, target):

                close_fraction = min(
                    PARTIAL_CLOSE,
                    remaining
                )

                realized_r += close_fraction * calculate_r(
                    direction,
                    entry,
                    target,
                    risk
                )

                remaining -= close_fraction
                target_hits[k] = True

                # After TP1:
                if k == 0:

                    if policy == "FAST_BE":
                        be_pending = True

                    elif policy == "CONFIRMED_BE":

                        if favorable(
                            direction,
                            close,
                            target
                        ):
                            be_pending = True

        if remaining <= 0.000001:

            exit_index = j
            exit_reason = "ALL_TARGETS"
            break

    # Close remaining volume at time limit
    if remaining > 0.000001:

        candle = df.iloc[last_index]
        final_price = float(candle["close"])

        realized_r += remaining * calculate_r(
            direction,
            entry,
            final_price,
            risk
        )

        exit_index = last_index

    if exit_index is None:
        exit_index = last_index

    return {
        "signal_time": str(
            df.iloc[signal_index]["decision_time"]
        ),
        "direction": direction,
        "setup": signal["setup"],
        "score": signal["score"],
        "policy": policy,
        "entry": entry,
        "initial_sl": initial_sl,
        "tp1": targets[0],
        "tp2": targets[1],
        "tp3": targets[2],
        "tp4": targets[3],
        "tp1_hit": target_hits[0],
        "tp2_hit": target_hits[1],
        "tp3_hit": target_hits[2],
        "tp4_hit": target_hits[3],
        "exit_reason": exit_reason,
        "exit_time": str(
            df.iloc[exit_index]["openTime"]
            + TIMEFRAMES["15m"]
        ),
        "net_R": realized_r,
        "bars_held": exit_index - entry_index + 1
    }, exit_index


def run_policy(df, candidates, policy):

    trades = []
    last_exit_index = -1
    skipped = 0

    for signal_index, signal in candidates:

        if signal_index <= last_exit_index:
            skipped += 1
            continue

        outcome = simulate_trade(
            df,
            signal_index,
            signal,
            policy
        )

        if outcome is None:
            continue

        trade, exit_index = outcome

        trades.append(trade)
        last_exit_index = exit_index

    return trades, skipped


def report(trades, policy, skipped):

    results = pd.DataFrame(trades)

    print("\n====================================")
    print("POLICY:", policy)
    print("====================================")

    print("COMPLETED:", len(results))
    print("SKIPPED OVERLAP:", skipped)

    if results.empty:
        print("No completed trades.")
        return

    wins = (results["net_R"] > 0).sum()
    losses = (results["net_R"] < 0).sum()
    breakeven = (results["net_R"] == 0).sum()

    total_r = results["net_R"].sum()

    equity = results["net_R"].cumsum()
    peak = equity.cummax()
    drawdown = peak - equity

    gross_profit = results.loc[
        results["net_R"] > 0, "net_R"
    ].sum()

    gross_loss = abs(
        results.loc[
            results["net_R"] < 0, "net_R"
        ].sum()
    )

    pf = (
        gross_profit / gross_loss
        if gross_loss > 0 else np.nan
    )

    print("WINS:", wins)
    print("LOSSES:", losses)
    print("BREAKEVEN:", breakeven)
    print(
        "WIN RATE:",
        round(100 * wins / len(results), 2),
        "%"
    )
    print("TOTAL NET R:", round(total_r, 2))
    print("MAX DRAWDOWN R:", round(drawdown.max(), 2))
    print(
        "PROFIT FACTOR:",
        round(pf, 2) if np.isfinite(pf) else "N/A"
    )

    print("\nBY DIRECTION")

    for direction in ["BUY", "SELL"]:

        part = results[
            results["direction"] == direction
        ]

        if len(part):
            print(
                direction,
                "| Trades:", len(part),
                "| Net R:", round(part["net_R"].sum(), 2)
            )

    print("\nBY SETUP")

    for setup in ["TREND", "RANGE", "BREAKOUT"]:

        part = results[
            results["setup"] == setup
        ]

        if len(part):
            print(
                setup,
                "| Trades:", len(part),
                "| Net R:", round(part["net_R"].sum(), 2)
            )

    print("\nTARGET HIT COUNTS")

    for k in range(1, 5):

        column = f"tp{k}_hit"

        print(
            f"TP{k}:",
            int(results[column].sum())
        )

    print("\nTRADE HISTORY")

    for _, trade in results.iterrows():

        print(
            trade["signal_time"],
            trade["direction"],
            trade["setup"],
            "Score:", trade["score"],
            "Net R:", round(trade["net_R"], 2),
            "Exit:", trade["exit_reason"]
        )

    return results


def main():

    print("\n========== GOLD AI BACKTEST PRO V3 ==========")

    df = add_indicators(load_data("15m"))

    df["decision_time"] = (
        df["openTime"] + TIMEFRAMES["15m"]
    )

    df = add_market_context(df)

    candidates = []

    for i in range(len(df) - 1):

        signal = detect_signal(df, i)

        if signal is not None:
            candidates.append((i, signal))

    print("RAW CANDIDATES:", len(candidates))

    all_results = []

    for policy in POLICIES:

        trades, skipped = run_policy(
            df,
            candidates,
            policy
        )

        results = report(
            trades,
            policy,
            skipped
        )

        if results is not None and not results.empty:
            all_results.append(results)

    if all_results:

        final = pd.concat(
            all_results,
            ignore_index=True
        )

        final.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig"
        )

        print("\nSAVED:", OUTPUT_FILE)

    print("\nCosts excluded unless COST_PRICE is configured.")
    print("Compare all prices with HivaEx.")
    print("Experimental backtest only.")
    print("No automatic trade execution.")


if __name__ == "__main__":
    main()
