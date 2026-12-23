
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
# GOLD AI BACKTEST PRO V5
# TREND ONLY - BUY / SELL ANALYSIS
# ==========================================

COST_PRICE = 0.0

OUTPUT_FILE = "backtest_pro_v5_results.csv"

PARTIAL_CLOSE = 0.25

TARGET_R = [
    0.5,
    1.0,
    1.5,
    2.0
]

MIN_TREND_SCORE = 75

SCORE_GROUPS = {
    "75-79": (75, 80),
    "80-84": (80, 85),
    "85+": (85, 1000)
}


# ==========================================
# BASIC FUNCTIONS
# ==========================================

def calculate_r(
    direction,
    entry,
    exit_price,
    risk
):

    if direction == "BUY":
        return (exit_price - entry) / risk

    return (entry - exit_price) / risk


def get_targets(
    direction,
    entry,
    risk
):

    if direction == "BUY":

        return [
            entry + risk * r
            for r in TARGET_R
        ]

    return [
        entry - risk * r
        for r in TARGET_R
    ]


def target_touched(
    direction,
    high,
    low,
    target
):

    if direction == "BUY":
        return high >= target

    return low <= target


# ==========================================
# TRADE SIMULATION
# ==========================================

def simulate_trade(
    df,
    signal_index,
    signal
):

    entry_index = signal_index + 1

    last_index = (
        entry_index + MAX_HOLD_BARS - 1
    )

    if last_index >= len(df):
        return None

    entry = float(
        df.iloc[entry_index]["open"]
    )

    atr = float(
        df.iloc[signal_index]["atr"]
    )

    if not np.isfinite(atr) or atr <= 0:
        return None

    direction = signal["direction"]

    risk = STOP_ATR * atr

    if direction == "BUY":
        initial_sl = entry - risk
    else:
        initial_sl = entry + risk

    targets = get_targets(
        direction,
        entry,
        risk
    )

    current_sl = initial_sl

    remaining = 1.0

    gross_r = 0.0

    target_hits = [
        False,
        False,
        False,
        False
    ]

    be_pending = False
    be_active = False

    exit_reason = "TIME_EXIT"
    exit_index = last_index

    # --------------------------------------
    # CANDLE LOOP
    # --------------------------------------

    for j in range(
        entry_index,
        last_index + 1
    ):

        candle = df.iloc[j]

        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])

        # Activate breakeven on next candle
        if be_pending and not be_active:

            current_sl = entry
            be_active = True
            be_pending = False

        # ----------------------------------
        # STOP LOSS FIRST
        # ----------------------------------

        if direction == "BUY":
            stop_hit = low <= current_sl
        else:
            stop_hit = high >= current_sl

        if stop_hit:

            gross_r += remaining * calculate_r(
                direction,
                entry,
                current_sl,
                risk
            )

            remaining = 0.0
            exit_index = j

            if be_active:
                exit_reason = "BREAKEVEN_STOP"
            else:
                exit_reason = "STOP_LOSS"

            break

        # ----------------------------------
        # TAKE PROFITS
        # ----------------------------------

        for k, target in enumerate(targets):

            if target_hits[k]:
                continue

            if remaining <= 0:
                break

            if target_touched(
                direction,
                high,
                low,
                target
            ):

                close_fraction = min(
                    PARTIAL_CLOSE,
                    remaining
                )

                gross_r += close_fraction * calculate_r(
                    direction,
                    entry,
                    target,
                    risk
                )

                remaining -= close_fraction

                target_hits[k] = True

                # FAST BE after TP1
                if k == 0:
                    be_pending = True

        # ----------------------------------
        # ALL TARGETS COMPLETED
        # ----------------------------------

        if remaining <= 0.000001:

            remaining = 0.0
            exit_index = j
            exit_reason = "ALL_TARGETS"

            break

    # --------------------------------------
    # TIME EXIT
    # --------------------------------------

    if remaining > 0.000001:

        final_price = float(
            df.iloc[last_index]["close"]
        )

        gross_r += remaining * calculate_r(
            direction,
            entry,
            final_price,
            risk
        )

        exit_index = last_index
        exit_reason = "TIME_EXIT"

    # --------------------------------------
    # COST
    # --------------------------------------

    cost_r = COST_PRICE / risk

    net_r = gross_r - cost_r

    score = float(signal["score"])

    if score < 80:
        score_group = "75-79"
    elif score < 85:
        score_group = "80-84"
    else:
        score_group = "85+"

    return {

        "signal_time": str(
            df.iloc[signal_index]["decision_time"]
        ),

        "direction": direction,

        "setup": signal["setup"],

        "score": score,

        "score_group": score_group,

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

        "gross_R": gross_r,

        "cost_R": cost_r,

        "net_R": net_r,

        "bars_held": (
            exit_index - entry_index + 1
        )
    }


# ==========================================
# DETECT TREND SIGNALS
# ==========================================

def find_candidates(df):

    candidates = []

    for i in range(len(df) - 1):

        signal = detect_signal(df, i)

        if signal is None:
            continue

        if signal.get("setup") != "TREND":
            continue

        if signal.get("direction") not in [
            "BUY",
            "SELL"
        ]:
            continue

        if float(signal.get("score", 0)) < MIN_TREND_SCORE:
            continue

        candidates.append(
            (i, signal)
        )

    return candidates


# ==========================================
# NON-OVERLAPPING SIGNALS
# ==========================================

def select_candidates(
    df,
    candidates
):

    selected = []

    last_allowed_index = -1

    for index, signal in candidates:

        if index <= last_allowed_index:
            continue

        # Fixed holding window for all trades
        if (
            index + MAX_HOLD_BARS >= len(df)
        ):
            continue

        selected.append(
            (index, signal)
        )

        last_allowed_index = (
            index + MAX_HOLD_BARS
        )

    return selected


# ==========================================
# RUN BACKTEST
# ==========================================

def run_backtest(
    df,
    candidates
):

    trades = []

    for index, signal in candidates:

        result = simulate_trade(
            df,
            index,
            signal
        )

        if result is not None:
            trades.append(result)

    return pd.DataFrame(trades)


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(results):

    if results.empty:
        return None

    total = len(results)

    wins = int(
        (results["net_R"] > 0).sum()
    )

    losses = int(
        (results["net_R"] < 0).sum()
    )

    breakeven = int(
        (results["net_R"] == 0).sum()
    )

    total_r = float(
        results["net_R"].sum()
    )

    gross_profit = float(
        results.loc[
            results["net_R"] > 0,
            "net_R"
        ].sum()
    )

    gross_loss = abs(
        float(
            results.loc[
                results["net_R"] < 0,
                "net_R"
            ].sum()
        )
    )

    if gross_loss > 0:
        pf = gross_profit / gross_loss
    else:
        pf = np.nan

    equity = results["net_R"].cumsum()

    peak = equity.cummax().clip(lower=0)

    drawdown = peak - equity

    return {

        "trades": total,

        "wins": wins,

        "losses": losses,

        "breakeven": breakeven,

        "win_rate": (
            wins / total * 100
        ),

        "total_net_R": total_r,

        "max_drawdown_R": float(
            drawdown.max()
        ),

        "profit_factor": pf,

        "average_R": (
            total_r / total
        )
    }


# ==========================================
# REPORT
# ==========================================

def print_metrics(
    title,
    results
):

    print("\n--------------------------------")
    print(title)
    print("--------------------------------")

    if results.empty:

        print("NO TRADES")

        return

    m = calculate_metrics(results)

    print("TRADES:", m["trades"])

    print("WINS:", m["wins"])

    print("LOSSES:", m["losses"])

    print("BREAKEVEN:", m["breakeven"])

    print(
        "WIN RATE:",
        round(m["win_rate"], 2),
        "%"
    )

    print(
        "TOTAL NET R:",
        round(m["total_net_R"], 2)
    )

    print(
        "AVERAGE R:",
        round(m["average_R"], 4)
    )

    print(
        "MAX DRAWDOWN R:",
        round(m["max_drawdown_R"], 2)
    )

    if np.isfinite(m["profit_factor"]):

        print(
            "PROFIT FACTOR:",
            round(m["profit_factor"], 2)
        )

    else:

        print("PROFIT FACTOR: N/A")


def print_breakdown(
    results,
    column,
    values
):

    for value in values:

        part = results[
            results[column] == value
        ]

        if part.empty:
            continue

        m = calculate_metrics(part)

        print(
            value,
            "| Trades:",
            m["trades"],
            "| Win:",
            round(m["win_rate"], 2),
            "%",
            "| Net R:",
            round(m["total_net_R"], 2),
            "| PF:",
            round(m["profit_factor"], 2)
            if np.isfinite(m["profit_factor"])
            else "N/A"
        )


# ==========================================
# TIME SPLIT REPORT
# ==========================================

def print_time_split(results):

    if results.empty:
        return

    print("\n========== TIME SPLIT ==========")

    ordered = results.sort_values(
        "signal_time"
    ).reset_index(drop=True)

    split = int(len(ordered) * 0.70)

    first = ordered.iloc[:split]
    second = ordered.iloc[split:]

    print_metrics(
        "FIRST 70% - DEVELOPMENT",
        first
    )

    print_metrics(
        "LAST 30% - OUT OF SAMPLE",
        second
    )


# ==========================================
# MAIN
# ==========================================

def main():

    print(
        "\n========== GOLD AI BACKTEST PRO V5 =========="
    )

    print("Loading 15m candles...")

    df = add_indicators(
        load_data("15m")
    )

    df["decision_time"] = (
        df["openTime"]
        + TIMEFRAMES["15m"]
    )

    print("Adding higher timeframe context...")

    df = add_market_context(df)

    print("Finding TREND signals...")

    candidates = find_candidates(df)

    print(
        "RAW TREND CANDIDATES:",
        len(candidates)
    )

    selected = select_candidates(
        df,
        candidates
    )

    print(
        "SELECTED NON-OVERLAPPING:",
        len(selected)
    )

    results = run_backtest(
        df,
        selected
    )

    if results.empty:

        print("NO COMPLETED TRADES")

        return

    # --------------------------------------
    # OVERALL
    # --------------------------------------

    print_metrics(
        "OVERALL TREND - FAST_BE",
        results
    )

    # --------------------------------------
    # BUY / SELL
    # --------------------------------------

    print("\n========== BY DIRECTION ==========")

    print_breakdown(
        results,
        "direction",
        ["BUY", "SELL"]
    )

    # --------------------------------------
    # QUALITY GROUPS
    # --------------------------------------

    print("\n========== BY QUALITY SCORE ==========")

    print_breakdown(
        results,
        "score_group",
        ["75-79", "80-84", "85+"]
    )

    # --------------------------------------
    # DIRECTION + QUALITY
    # --------------------------------------

    print("\n========== DIRECTION + QUALITY ==========")

    for direction in ["BUY", "SELL"]:

        part = results[
            results["direction"] == direction
        ]

        print("\nDIRECTION:", direction)

        print_breakdown(
            part,
            "score_group",
            ["75-79", "80-84", "85+"]
        )

    # --------------------------------------
    # EXIT REASONS
    # --------------------------------------

    print("\n========== EXIT REASONS ==========")

    print(
        results["exit_reason"].value_counts()
    )

    # --------------------------------------
    # TARGET HITS
    # --------------------------------------

    print("\n========== TARGET HITS ==========")

    for k in range(1, 5):

        print(
            f"TP{k}:",
            int(results[f"tp{k}_hit"].sum())
        )

    # --------------------------------------
    # OUT OF SAMPLE
    # --------------------------------------

    print_time_split(results)

    # --------------------------------------
    # SAVE
    # --------------------------------------

    results.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSAVED:", OUTPUT_FILE)

    print("\n========== IMPORTANT ==========")

    print("TREND strategy only.")

    print("BUY and SELL evaluated separately.")

    print("FAST_BE policy.")

    print("COST_PRICE:", COST_PRICE)

    print(
        "COST_PRICE is currently zero. "
        "Real trading costs are not included."
    )

    print(
        "The last 30 percent is a chronological "
        "holdout, but parameters were not "
        "independently optimized on it."
    )

    print(
        "Same-candle stop/target ambiguity "
        "is resolved conservatively."
    )

    print("Experimental analysis only.")

    print("Compare all prices with HivaEx.")

    print("No automatic trade execution.")


if __name__ == "__main__":
    main()
