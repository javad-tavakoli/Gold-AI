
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

# هزینه رفت و برگشت معامله بر حسب قیمت طلا
# فعلاً صفر است؛ بعداً با هزینه واقعی HivaEx تنظیم می‌کنیم.
COST_PRICE = 0.0

OUTPUT_FILE = "backtest_pro_results.csv"


def calculate_r(direction, entry, exit_price, risk):
    if direction == "BUY":
        profit = exit_price - entry
    else:
        profit = entry - exit_price

    profit -= COST_PRICE
    return profit / risk


def run_backtest():

    print("\n========== GOLD AI BACKTEST PRO V2 ==========")

    # دریافت اطلاعات
    df = add_indicators(load_data("15m"))

    df["decision_time"] = (
        df["openTime"] + TIMEFRAMES["15m"]
    )

    df = add_market_context(df)

    trades = []
    raw_candidates = 0
    skipped_overlap = 0
    open_trades = 0

    i = 0

    while i < len(df) - 1:

        signal = detect_signal(df, i)

        if signal is None:
            i += 1
            continue

        raw_candidates += 1

        entry_index = i + 1

        entry_row = df.iloc[entry_index]

        entry = float(entry_row["open"])
        atr = float(df.iloc[i]["atr"])

        if not np.isfinite(atr) or atr <= 0:
            i += 1
            continue

        direction = signal["direction"]

        if direction == "BUY":
            sl = entry - STOP_ATR * atr
            tp = entry + (entry - sl) * 2.0
        else:
            sl = entry + STOP_ATR * atr
            tp = entry - (sl - entry) * 2.0

        risk = abs(entry - sl)

        if risk <= 0:
            i += 1
            continue

        # حداکثر 24 کندل برای بررسی معامله
        last_index = min(
            entry_index + MAX_HOLD_BARS - 1,
            len(df) - 1
        )

        # اگر داده کافی برای تکمیل معامله نداریم،
        # آن را معامله باز حساب می‌کنیم.
        if entry_index + MAX_HOLD_BARS - 1 >= len(df):
            open_trades += 1
            break

        result = "TIME_EXIT"
        exit_price = None
        exit_index = None

        for j in range(entry_index, last_index + 1):

            candle = df.iloc[j]

            if direction == "BUY":
                stop_hit = candle["low"] <= sl
                target_hit = candle["high"] >= tp
            else:
                stop_hit = candle["high"] >= sl
                target_hit = candle["low"] <= tp

            # اگر حد ضرر و سود در یک کندل لمس شوند،
            # محافظه‌کارانه حد ضرر را در نظر می‌گیریم.
            if stop_hit:
                result = "LOSS"
                exit_price = sl
                exit_index = j
                break

            if target_hit:
                result = "WIN"
                exit_price = tp
                exit_index = j
                break

        # اگر هیچ‌کدام لمس نشدند، خروج در پایان زمان مجاز
        if exit_price is None:
            exit_index = last_index
            exit_price = float(df.iloc[last_index]["close"])

        r_multiple = calculate_r(
            direction,
            entry,
            exit_price,
            risk
        )

        if r_multiple > 0.000001:
            result = "WIN"
        elif r_multiple < -0.000001:
            result = "LOSS"
        else:
            result = "BREAKEVEN"

        trades.append({
            "signal_time": str(df.iloc[i]["decision_time"]),
            "direction": direction,
            "setup": signal["setup"],
            "score": signal["score"],
            "entry": entry,
            "stop_loss": sl,
            "take_profit": tp,
            "exit": exit_price,
            "exit_time": str(
                df.iloc[exit_index]["openTime"]
                + TIMEFRAMES["15m"]
            ),
            "result": result,
            "R": r_multiple
        })

        # معامله بعدی فقط پس از بسته‌شدن معامله فعلی
        i = exit_index + 1

    # ذخیره نتایج
    results = pd.DataFrame(trades)

    if not results.empty:
        results.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig"
        )

    print("\n========== BACKTEST SUMMARY ==========")

    print("RAW CANDIDATES:", raw_candidates)
    print("COMPLETED TRADES:", len(trades))
    print("OPEN / INCOMPLETE:", open_trades)
    print("SKIPPED OVERLAP:", skipped_overlap)

    if results.empty:
        print("No completed trades.")
        return

    wins = (results["result"] == "WIN").sum()
    losses = (results["result"] == "LOSS").sum()
    breakeven = (results["result"] == "BREAKEVEN").sum()

    total = len(results)

    total_r = results["R"].sum()

    win_rate = (
        wins / total * 100
        if total > 0 else 0
    )

    # محاسبه افت سرمایه بر اساس R تجمعی
    equity = results["R"].cumsum()
    peak = equity.cummax()
    drawdown = peak - equity
    max_drawdown = drawdown.max()

    gross_profit = results.loc[
        results["R"] > 0, "R"
    ].sum()

    gross_loss = abs(
        results.loc[results["R"] < 0, "R"].sum()
    )

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0 else np.nan
    )

    print("WINS:", wins)
    print("LOSSES:", losses)
    print("BREAKEVEN:", breakeven)
    print("WIN RATE:", round(win_rate, 2), "%")
    print("TOTAL NET R:", round(total_r, 2))
    print("MAX DRAWDOWN R:", round(max_drawdown, 2))
    print("PROFIT FACTOR:", round(profit_factor, 2)
          if np.isfinite(profit_factor) else "N/A")

    print("\n========== BY DIRECTION ==========")

    for direction in ["BUY", "SELL"]:

        part = results[
            results["direction"] == direction
        ]

        if len(part) == 0:
            continue

        print(
            direction,
            "| Trades:", len(part),
            "| Wins:", (part["result"] == "WIN").sum(),
            "| Net R:", round(part["R"].sum(), 2)
        )

    print("\n========== BY SETUP ==========")

    for setup in results["setup"].unique():

        part = results[results["setup"] == setup]

        print(
            setup,
            "| Trades:", len(part),
            "| Wins:", (part["result"] == "WIN").sum(),
            "| Net R:", round(part["R"].sum(), 2)
        )

    print("\n========== TRADE HISTORY ==========")

    for _, trade in results.iterrows():

        print(
            trade["signal_time"],
            trade["direction"],
            trade["setup"],
            "Score:", trade["score"],
            "Result:", trade["result"],
            "R:", round(trade["R"], 2)
        )

    print("\nSaved:", OUTPUT_FILE)
    print("Costs excluded unless COST_PRICE is configured.")
    print("Compare all prices with HivaEx.")
    print("Experimental backtest only. No live trading.")


if __name__ == "__main__":
    run_backtest()
