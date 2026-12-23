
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
# GOLD AI BACKTEST PRO V4
# PAIRED POLICY COMPARISON
# ==========================================

# هزینه رفت و برگشت معامله بر حسب واحد قیمت طلا
# فعلاً صفر است؛ بعداً با هزینه واقعی HivaEx تنظیم می‌کنیم.
COST_PRICE = 0.0

OUTPUT_FILE = "backtest_pro_v4_results.csv"

TARGET_R = [0.5, 1.0, 1.5, 2.0]
PARTIAL_CLOSE = 0.25

POLICIES = [
    "FAST_BE",
    "CONFIRMED_BE"
]


# ==========================================
# TARGETS AND CALCULATIONS
# ==========================================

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


def calculate_gross_r(
    direction,
    entry,
    exit_price,
    risk
):

    if direction == "BUY":
        profit = exit_price - entry
    else:
        profit = entry - exit_price

    return profit / risk


# ==========================================
# SIMULATE ONE TRADE
# ==========================================

def simulate_trade(
    df,
    signal_index,
    signal,
    policy
):

    entry_index = signal_index + 1

    if entry_index >= len(df):
        return None

    # برای ارزیابی کامل، تمام کندل‌های دوره نگهداری
    # باید در داده موجود باشند.
    last_index = (
        entry_index + MAX_HOLD_BARS - 1
    )

    if last_index >= len(df):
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

    exit_index = None
    exit_reason = "TIME_EXIT"

    # ======================================
    # CANDLE LOOP
    # ======================================

    for j in range(
        entry_index,
        last_index + 1
    ):

        candle = df.iloc[j]

        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])

        # فعال شدن حد ضرر سربه‌سر
        # از کندل بعدی
        if be_pending and not be_active:

            current_sl = entry
            be_active = True
            be_pending = False

        # ----------------------------------
        # STOP LOSS CHECK
        # ----------------------------------

        if direction == "BUY":
            stop_hit = low <= current_sl
        else:
            stop_hit = high >= current_sl

        # در صورت برخورد حد ضرر و هدف در یک کندل،
        # فرض محافظه‌کارانه: ابتدا حد ضرر
        if stop_hit:

            gross_r += remaining * calculate_gross_r(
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
        # TAKE PROFIT CHECK
        # ----------------------------------

        for k, target in enumerate(targets):

            if target_hits[k]:
                continue

            if remaining <= 0:
                break

            market_price = (
                high if direction == "BUY"
                else low
            )

            if favorable(
                direction,
                market_price,
                target
            ):

                close_fraction = min(
                    PARTIAL_CLOSE,
                    remaining
                )

                gross_r += close_fraction * (
                    calculate_gross_r(
                        direction,
                        entry,
                        target,
                        risk
                    )
                )

                remaining -= close_fraction
                target_hits[k] = True

                # بعد از برخورد به TP1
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

        # ----------------------------------
        # ALL TARGETS HIT
        # ----------------------------------

        if remaining <= 0.000001:

            remaining = 0.0
            exit_index = j
            exit_reason = "ALL_TARGETS"
            break

    # ======================================
    # TIME EXIT
    # ======================================

    if remaining > 0.000001:

        candle = df.iloc[last_index]

        final_price = float(candle["close"])

        gross_r += remaining * calculate_gross_r(
            direction,
            entry,
            final_price,
            risk
        )

        exit_index = last_index
        exit_reason = "TIME_EXIT"

    if exit_index is None:
        exit_index = last_index

    # ======================================
    # TRANSACTION COST
    # ======================================

    # هزینه به ازای کل حجم معامله
    cost_r = COST_PRICE / risk

    net_r = gross_r - cost_r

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

        "gross_R": gross_r,
        "cost_R": cost_r,
        "net_R": net_r,

        "bars_held": (
            exit_index - entry_index + 1
        )
    }


# ==========================================
# SELECT COMMON SIGNALS
# ==========================================

def select_common_candidates(
    df,
    candidates
):

    selected = []

    last_allowed_index = -1

    for signal_index, signal in candidates:

        # برای هر دو روش، سیگنال‌های یکسان
        # و بدون هم‌پوشانی انتخاب می‌شوند.
        if signal_index <= last_allowed_index:
            continue

        selected.append(
            (signal_index, signal)
        )

        # پنجره ثابت برای مقایسه منصفانه
        last_allowed_index = (
            signal_index + MAX_HOLD_BARS
        )

    return selected


# ==========================================
# RUN POLICY ON COMMON SIGNALS
# ==========================================

def run_policy(
    df,
    candidates,
    policy
):

    trades = []

    for signal_index, signal in candidates:

        outcome = simulate_trade(
            df,
            signal_index,
            signal,
            policy
        )

        if outcome is None:
            continue

        trades.append(outcome)

    return trades


# ==========================================
# PERFORMANCE METRICS
# ==========================================

def calculate_metrics(results):

    if results.empty:
        return None

    wins = (
        results["net_R"] > 0
    ).sum()

    losses = (
        results["net_R"] < 0
    ).sum()

    breakeven = (
        results["net_R"] == 0
    ).sum()

    total = len(results)

    total_r = results["net_R"].sum()

    equity = results["net_R"].cumsum()

    # شروع منحنی سرمایه از صفر
    peak = equity.cummax().clip(lower=0)

    drawdown = peak - equity

    gross_profit = results.loc[
        results["net_R"] > 0,
        "net_R"
    ].sum()

    gross_loss = abs(
        results.loc[
            results["net_R"] < 0,
            "net_R"
        ].sum()
    )

    if gross_loss > 0:
        profit_factor = (
            gross_profit / gross_loss
        )
    else:
        profit_factor = np.nan

    return {
        "trades": total,
        "wins": int(wins),
        "losses": int(losses),
        "breakeven": int(breakeven),

        "win_rate": (
            100 * wins / total
        ),

        "total_net_R": total_r,

        "max_drawdown_R": (
            drawdown.max()
        ),

        "profit_factor": profit_factor
    }


# ==========================================
# PRINT REPORT
# ==========================================

def print_group_report(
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

        metrics = calculate_metrics(part)

        print(
            value,
            "| Trades:",
            metrics["trades"],
            "| Win Rate:",
            round(metrics["win_rate"], 2),
            "%",
            "| Net R:",
            round(metrics["total_net_R"], 2),
            "| PF:",
            round(
                metrics["profit_factor"], 2
            ) if np.isfinite(
                metrics["profit_factor"]
            ) else "N/A"
        )


def report(
    trades,
    policy
):

    results = pd.DataFrame(trades)

    print("\n====================================")
    print("POLICY:", policy)
    print("====================================")

    if results.empty:
        print("No completed trades.")
        return results

    metrics = calculate_metrics(results)

    print("COMPLETED:", metrics["trades"])
    print("WINS:", metrics["wins"])
    print("LOSSES:", metrics["losses"])
    print("BREAKEVEN:", metrics["breakeven"])

    print(
        "WIN RATE:",
        round(metrics["win_rate"], 2),
        "%"
    )

    print(
        "TOTAL NET R:",
        round(metrics["total_net_R"], 2)
    )

    print(
        "MAX DRAWDOWN R:",
        round(metrics["max_drawdown_R"], 2)
    )

    if np.isfinite(metrics["profit_factor"]):
        print(
            "PROFIT FACTOR:",
            round(metrics["profit_factor"], 2)
        )
    else:
        print("PROFIT FACTOR: N/A")

    print("\n---------- BY DIRECTION ----------")

    print_group_report(
        results,
        "direction",
        ["BUY", "SELL"]
    )

    print("\n---------- BY SETUP ----------")

    print_group_report(
        results,
        "setup",
        ["TREND", "BREAKOUT", "RANGE"]
    )

    print("\n---------- TARGET HITS ----------")

    for k in range(1, 5):

        column = f"tp{k}_hit"

        print(
            f"TP{k}:",
            int(results[column].sum())
        )

    print("\n---------- EXIT REASONS ----------")

    print(
        results["exit_reason"].value_counts()
    )

    return results


# ==========================================
# MAIN
# ==========================================

def main():

    print(
        "\n========== GOLD AI BACKTEST PRO V4 =========="
    )

    print("Loading 15m data...")

    df = add_indicators(
        load_data("15m")
    )

    df["decision_time"] = (
        df["openTime"]
        + TIMEFRAMES["15m"]
    )

    print("Adding 1h and 4h market context...")

    df = add_market_context(df)

    # --------------------------------------
    # FIND ALL SIGNALS
    # --------------------------------------

    candidates = []

    print("Detecting signals...")

    for i in range(len(df) - 1):

        signal = detect_signal(df, i)

        if signal is not None:

            candidates.append(
                (i, signal)
            )

    print(
        "\nRAW CANDIDATES:",
        len(candidates)
    )

    # --------------------------------------
    # SELECT ONE COMMON SIGNAL SET
    # --------------------------------------

    common_candidates = select_common_candidates(
        df,
        candidates
    )

    print(
        "COMMON NON-OVERLAPPING SIGNALS:",
        len(common_candidates)
    )

    # --------------------------------------
    # RUN BOTH POLICIES
    # --------------------------------------

    all_results = []

    for policy in POLICIES:

        trades = run_policy(
            df,
            common_candidates,
            policy
        )

        results = report(
            trades,
            policy
        )

        if not results.empty:
            all_results.append(results)

    # --------------------------------------
    # SAVE RESULTS
    # --------------------------------------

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

        print(
            "\nSAVED:",
            OUTPUT_FILE
        )

    # --------------------------------------
    # FINAL NOTES
    # --------------------------------------

    print("\n========== IMPORTANT NOTES ==========")

    print("Both policies use the same signal set.")

    print(
        "Non-overlapping signals are selected "
        "using a fixed holding window."
    )

    print(
        "COST_PRICE:",
        COST_PRICE
    )

    print(
        "Costs are deducted in price units "
        "per full trade."
    )

    print(
        "Same-candle stop and target ambiguity "
        "is handled conservatively: stop first."
    )

    print(
        "Compare all prices with HivaEx."
    )

    print(
        "Experimental backtest only."
    )

    print(
        "No automatic trade execution."
    )


if __name__ == "__main__":
    main()
