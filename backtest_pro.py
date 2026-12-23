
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
# GOLD AI - BACKTEST PRO V6
# TREND ONLY - SCORE 85+
# ==========================================

MIN_SCORE = 85

TARGET_R = [0.5, 1.0, 1.5, 2.0]
PARTIAL_CLOSE = 0.25

# مجموع هزینه رفت و برگشت معامله بر حسب واحد قیمت XAUUSD
# فعلاً صفر است؛ بعداً باید با هزینه واقعی HivaEx تنظیم شود.
COST_PRICE = 0.0

OUTPUT_FILE = "backtest_pro_v6_results.csv"

DEVELOPMENT_RATIO = 0.70


# ==========================================
# DATA
# ==========================================

def prepare_data():

    print("\nLoading 15m candles...")

    df = add_indicators(load_data("15m"))

    if df is None or len(df) == 0:
        raise ValueError("15m data is empty.")

    print("Adding higher timeframe context...")

    df["decision_time"] = (
        df["openTime"] + TIMEFRAMES["15m"]
    )

    df = add_market_context(df)

    df = df.sort_values("openTime").reset_index(drop=True)

    required = [
        "openTime",
        "open",
        "high",
        "low",
        "close",
        "atr"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return df


# ==========================================
# SCORE GROUP
# ==========================================

def score_group(score):

    if score >= 85:
        return "85+"

    return "BELOW_85"


# ==========================================
# FIND RAW CANDIDATES
# ==========================================

def find_candidates(df, split_index):

    print("\nFinding TREND signals with score 85+...")

    development = []
    out_of_sample = []

    # برای کامل بودن دوره نگهداری، معاملات نزدیک انتهای
    # دیتاست وارد بک‌تست نمی‌شوند.
    last_signal_index = (
        len(df) - MAX_HOLD_BARS - 2
    )

    for i in range(last_signal_index + 1):

        signal = detect_signal(df, i)

        if signal is None:
            continue

        if signal.get("setup") != "TREND":
            continue

        direction = signal.get("direction")

        if direction not in ["BUY", "SELL"]:
            continue

        try:
            score = float(signal.get("score", 0))
        except (TypeError, ValueError):
            continue

        if score < MIN_SCORE:
            continue

        candidate = {
            "index": i,
            "signal": signal,
            "score": score,
            "direction": direction
        }

        # معامله توسعه باید قبل از مرز 70 درصد
        # به طور کامل قابل بسته شدن باشد.
        if i >= split_index:
            out_of_sample.append(candidate)

        elif i + 1 + MAX_HOLD_BARS < split_index:
            development.append(candidate)

    print("RAW DEVELOPMENT:", len(development))
    print("RAW OUT OF SAMPLE:", len(out_of_sample))

    return development, out_of_sample


# ==========================================
# SELECT NON-OVERLAPPING CANDIDATES
# ==========================================

def select_candidates(candidates):

    selected = []
    last_exit_index = -1

    candidates = sorted(
        candidates,
        key=lambda x: x["index"]
    )

    for candidate in candidates:

        index = candidate["index"]

        # ورود در کندل بعدی انجام می‌شود.
        entry_index = index + 1

        if entry_index <= last_exit_index:
            continue

        selected.append(candidate)

        # حداکثر دوره نگهداری معامله
        last_exit_index = (
            entry_index + MAX_HOLD_BARS - 1
        )

    return selected


# ==========================================
# PRICE HELPERS
# ==========================================

def stop_touched(direction, row, stop):

    if direction == "BUY":
        return row["low"] <= stop

    return row["high"] >= stop


def stop_fill_price(direction, row, stop):

    # در صورت گپ، قیمت باز شدن کندل لحاظ می‌شود.
    if direction == "BUY":

        if row["open"] <= stop:
            return float(row["open"])

    else:

        if row["open"] >= stop:
            return float(row["open"])

    return float(stop)


def target_touched(direction, row, target):

    if direction == "BUY":
        return row["high"] >= target

    return row["low"] <= target


# ==========================================
# SIMULATE ONE TRADE
# ==========================================

def simulate_trade(df, candidate, split_name):

    signal_index = candidate["index"]
    signal = candidate["signal"]

    direction = candidate["direction"]
    score = candidate["score"]

    entry_index = signal_index + 1

    signal_row = df.iloc[signal_index]
    entry_row = df.iloc[entry_index]

    entry = float(entry_row["open"])
    atr = float(signal_row["atr"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    risk = STOP_ATR * atr

    if not np.isfinite(risk) or risk <= 0:
        return None

    if direction == "BUY":
        sign = 1
        initial_sl = entry - risk
        targets = [
            entry + risk * r for r in TARGET_R
        ]

    else:
        sign = -1
        initial_sl = entry + risk
        targets = [
            entry - risk * r for r in TARGET_R
        ]

    current_stop = initial_sl

    remaining = 1.0
    realized_R = 0.0

    target_hits = [False, False, False, False]

    be_pending = False

    exit_reason = None
    exit_price = None
    exit_time = None
    bars_held = 0

    final_index = min(
        entry_index + MAX_HOLD_BARS - 1,
        len(df) - 1
    )

    for j in range(entry_index, final_index + 1):

        row = df.iloc[j]

        bars_held += 1

        # FAST_BE:
        # حد ضرر سر به سر از کندل بعد از TP1 فعال می‌شود.
        if be_pending:

            current_stop = entry
            be_pending = False

        # ----------------------------------
        # STOP FIRST - CONSERVATIVE RULE
        # ----------------------------------

        if stop_touched(direction, row, current_stop):

            fill = stop_fill_price(
                direction,
                row,
                current_stop
            )

            realized_R += (
                remaining *
                ((fill - entry) * sign / risk)
            )

            exit_price = fill
            exit_time = row["openTime"]

            if abs(fill - entry) < 1e-9:
                exit_reason = "BREAKEVEN_STOP"
            elif current_stop == initial_sl:
                exit_reason = "STOP_LOSS"
            else:
                exit_reason = "BREAKEVEN_STOP"

            remaining = 0.0
            break

        # ----------------------------------
        # TARGETS
        # ----------------------------------

        for k, target in enumerate(targets):

            if target_hits[k]:
                continue

            if not target_touched(direction, row, target):
                break

            target_hits[k] = True

            closed_size = min(
                PARTIAL_CLOSE,
                remaining
            )

            target_profit_R = (
                (target - entry) * sign / risk
            )

            realized_R += (
                closed_size * target_profit_R
            )

            remaining -= closed_size

            # بعد از رسیدن به TP1،
            # حد ضرر از کندل بعد به نقطه ورود منتقل می‌شود.
            if k == 0:
                be_pending = True

            if remaining <= 1e-9:
                remaining = 0.0
                exit_reason = "ALL_TARGETS"
                exit_price = target
                exit_time = row["openTime"]
                break

        if remaining <= 0:
            break

    # ----------------------------------
    # TIME EXIT
    # ----------------------------------

    if remaining > 1e-9:

        last_row = df.iloc[final_index]

        exit_price = float(last_row["close"])
        exit_time = last_row["openTime"]

        realized_R += (
            remaining *
            ((exit_price - entry) * sign / risk)
        )

        exit_reason = "TIME_EXIT"

        remaining = 0.0

    # ----------------------------------
    # COST
    # ----------------------------------

    gross_R = realized_R

    # هزینه کل معامله به R تبدیل می‌شود.
    cost_R = COST_PRICE / risk

    net_R = gross_R - cost_R

    return {
        "split": split_name,
        "signal_time": signal_row["decision_time"],
        "entry_time": entry_row["openTime"],
        "direction": direction,
        "setup": "TREND",
        "score": score,
        "score_group": score_group(score),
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
        "exit_price": exit_price,
        "exit_time": exit_time,
        "exit_reason": exit_reason,
        "gross_R": gross_R,
        "cost_R": cost_R,
        "net_R": net_R,
        "bars_held": bars_held
    }


# ==========================================
# RUN CANDIDATES
# ==========================================

def run_candidates(df, candidates, split_name):

    selected = select_candidates(candidates)

    print(
        f"\n{split_name} SELECTED NON-OVERLAPPING:",
        len(selected)
    )

    trades = []

    for candidate in selected:

        result = simulate_trade(
            df,
            candidate,
            split_name
        )

        if result is not None:
            trades.append(result)

    return trades


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(trades):

    if len(trades) == 0:

        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "breakeven": 0,
            "win_rate": 0.0,
            "net_R": 0.0,
            "average_R": 0.0,
            "max_drawdown": 0.0,
            "profit_factor": 0.0
        }

    results = np.array(
        [t["net_R"] for t in trades],
        dtype=float
    )

    wins = int(np.sum(results > 1e-9))
    losses = int(np.sum(results < -1e-9))
    breakeven = len(results) - wins - losses

    gross_profit = float(
        results[results > 0].sum()
    )

    gross_loss = abs(float(
        results[results < 0].sum()
    ))

    if gross_loss > 0:
        pf = gross_profit / gross_loss
    elif gross_profit > 0:
        pf = float("inf")
    else:
        pf = 0.0

    equity = np.cumsum(results)

    peaks = np.maximum.accumulate(
        np.concatenate(([0.0], equity))
    )[1:]

    drawdowns = peaks - equity

    max_drawdown = float(
        np.max(drawdowns)
    ) if len(drawdowns) else 0.0

    return {
        "trades": len(results),
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "win_rate": wins / len(results) * 100,
        "net_R": float(results.sum()),
        "average_R": float(results.mean()),
        "max_drawdown": max_drawdown,
        "profit_factor": pf
    }


# ==========================================
# PRINT SUMMARY
# ==========================================

def print_summary(title, trades):

    m = calculate_metrics(trades)

    print("\n--------------------------------")
    print(title)
    print("--------------------------------")

    print("TRADES:", m["trades"])
    print("WINS:", m["wins"])
    print("LOSSES:", m["losses"])
    print("BREAKEVEN:", m["breakeven"])

    print("WIN RATE:", round(m["win_rate"], 2), "%")
    print("TOTAL NET R:", round(m["net_R"], 2))
    print("AVERAGE R:", round(m["average_R"], 4))
    print("MAX DRAWDOWN R:", round(m["max_drawdown"], 2))

    pf = m["profit_factor"]

    if np.isinf(pf):
        print("PROFIT FACTOR: INF")
    else:
        print("PROFIT FACTOR:", round(pf, 2))


# ==========================================
# DIRECTION REPORT
# ==========================================

def print_direction_report(title, trades):

    print("\n==========", title, "==========")

    for direction in ["BUY", "SELL"]:

        subset = [
            t for t in trades
            if t["direction"] == direction
        ]

        m = calculate_metrics(subset)

        print(
            direction,
            "| Trades:", m["trades"],
            "| Win:", round(m["win_rate"], 2), "%",
            "| Net R:", round(m["net_R"], 2),
            "| PF:", round(m["profit_factor"], 2)
        )


# ==========================================
# EXIT REPORT
# ==========================================

def print_exit_report(trades):

    print("\n========== EXIT REASONS ==========")

    if not trades:
        print("No trades.")
        return

    counts = pd.Series(
        [t["exit_reason"] for t in trades]
    ).value_counts()

    print(counts.to_string())


# ==========================================
# TARGET REPORT
# ==========================================

def print_target_report(trades):

    print("\n========== TARGET HITS ==========")

    for k in range(1, 5):

        count = sum(
            bool(t[f"tp{k}_hit"])
            for t in trades
        )

        print(f"TP{k}:", count)


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n========== GOLD AI BACKTEST PRO V6 ==========")

    df = prepare_data()

    if len(df) < 500:
        raise ValueError("Not enough historical candles.")

    split_index = int(
        len(df) * DEVELOPMENT_RATIO
    )

    split_time = df.iloc[split_index]["openTime"]

    print("\nTOTAL CANDLES:", len(df))
    print("DEVELOPMENT SPLIT:", split_index)
    print("SPLIT TIME:", split_time)

    development_candidates, oos_candidates = (
        find_candidates(df, split_index)
    )

    development_trades = run_candidates(
        df,
        development_candidates,
        "DEVELOPMENT"
    )

    oos_trades = run_candidates(
        df,
        oos_candidates,
        "OUT_OF_SAMPLE"
    )

    # ----------------------------------
    # DEVELOPMENT
    # ----------------------------------

    print_summary(
        "FIRST 70% - DEVELOPMENT",
        development_trades
    )

    print_direction_report(
        "DEVELOPMENT BY DIRECTION",
        development_trades
    )

    # ----------------------------------
    # OUT OF SAMPLE
    # ----------------------------------

    print_summary(
        "LAST 30% - OUT OF SAMPLE",
        oos_trades
    )

    print_direction_report(
        "OUT OF SAMPLE BY DIRECTION",
        oos_trades
    )

    # ----------------------------------
    # ALL TRADES
    # ----------------------------------

    all_trades = (
        development_trades + oos_trades
    )

    print_summary(
        "ALL V6 TRADES",
        all_trades
    )

    print_exit_report(all_trades)
    print_target_report(all_trades)

    # ----------------------------------
    # SAVE CSV
    # ----------------------------------

    result_df = pd.DataFrame(all_trades)

    result_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSAVED:", OUTPUT_FILE)

    print("\n========== IMPORTANT ==========")

    print("TREND strategy only.")
    print("Minimum score:", MIN_SCORE)
    print("BUY and SELL evaluated separately.")
    print("FAST_BE policy.")
    print("Development and OOS selected separately.")
    print("Incomplete end-of-data trades excluded.")
    print("Same-candle stop/target ambiguity is conservative.")
    print("COST_PRICE:", COST_PRICE)
    print("Real trading costs must be measured and included.")
    print("Experimental analysis only.")
    print("Compare all prices with HivaEx.")
    print("No automatic trade execution.")


if __name__ == "__main__":
    main()
