
import os
import pandas as pd
import numpy as np

DATA_DIR = "data"

# تنظیمات استراتژی
EMA_FAST = 20
EMA_SLOW = 50
RSI_PERIOD = 14
ATR_PERIOD = 14
LOOKBACK = 20

ATR_MULTIPLIER = 1.5
TP1_R = 1.5
TP2_R = 2.5

# فعلاً هزینه معاملات لحاظ نمی‌شود
SPREAD_PRICE = 0.0
FEE_PER_TRADE = 0.0


def load_data(timeframe):
    path = os.path.join(DATA_DIR, f"XAUUSD_{timeframe}.csv")

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)

    required = ["openTime", "open", "high", "low", "close"]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column {col} in {path}")

    df["openTime"] = pd.to_datetime(
        df["openTime"], utc=True, errors="coerce"
    )

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required)
    df = df.drop_duplicates("openTime")
    df = df.sort_values("openTime").reset_index(drop=True)

    return df


def add_indicators(df):
    df = df.copy()

    df["ema20"] = df["close"].ewm(
        span=EMA_FAST, adjust=False
    ).mean()

    df["ema50"] = df["close"].ewm(
        span=EMA_SLOW, adjust=False
    ).mean()

    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / RSI_PERIOD,
        adjust=False,
        min_periods=RSI_PERIOD
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / RSI_PERIOD,
        adjust=False,
        min_periods=RSI_PERIOD
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    previous_close = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["atr"] = tr.ewm(
        alpha=1 / ATR_PERIOD,
        adjust=False,
        min_periods=ATR_PERIOD
    ).mean()

    df["trend"] = "NEUTRAL"

    df.loc[
        (df["close"] > df["ema20"]) &
        (df["ema20"] > df["ema50"]),
        "trend"
    ] = "UP"

    df.loc[
        (df["close"] < df["ema20"]) &
        (df["ema20"] < df["ema50"]),
        "trend"
    ] = "DOWN"

    return df


def prepare_data():
    m15 = add_indicators(load_data("15m"))
    h1 = add_indicators(load_data("1h"))
    h4 = add_indicators(load_data("4h"))

    # زمان بسته‌شدن هر کندل
    m15["decision_time"] = (
        m15["openTime"] + pd.Timedelta(minutes=15)
    )

    h1["available_time"] = (
        h1["openTime"] + pd.Timedelta(hours=1)
    )

    h4["available_time"] = (
        h4["openTime"] + pd.Timedelta(hours=4)
    )

    # فقط اطلاعات کندل‌های تایم‌فریم بالاتر
    # که تا زمان تصمیم بسته شده‌اند استفاده می‌شود.
    h1 = h1[[
        "available_time", "trend"
    ]].rename(columns={"trend": "trend_1h"})

    h4 = h4[[
        "available_time", "trend"
    ]].rename(columns={"trend": "trend_4h"})

    m15 = pd.merge_asof(
        m15.sort_values("decision_time"),
        h1.sort_values("available_time"),
        left_on="decision_time",
        right_on="available_time",
        direction="backward"
    )

    m15 = pd.merge_asof(
        m15.sort_values("decision_time"),
        h4.sort_values("available_time"),
        left_on="decision_time",
        right_on="available_time",
        direction="backward"
    )

    # حمایت و مقاومت فقط از کندل‌های قبلی
    m15["support"] = (
        m15["low"].shift(1).rolling(LOOKBACK).min()
    )

    m15["resistance"] = (
        m15["high"].shift(1).rolling(LOOKBACK).max()
    )

    return m15


def find_signal(row):
    values = [
        row["trend_1h"],
        row["trend_4h"],
        row["rsi"],
        row["atr"],
        row["support"],
        row["resistance"]
    ]

    if any(pd.isna(x) for x in values):
        return "WAIT"

    bullish = row["close"] > row["open"]
    bearish = row["close"] < row["open"]

    support_rejection = (
        row["low"] <= row["support"] + 0.2 * row["atr"]
        and row["close"] > row["support"]
        and bullish
    )

    resistance_rejection = (
        row["high"] >= row["resistance"] - 0.2 * row["atr"]
        and row["close"] < row["resistance"]
        and bearish
    )

    breakout = row["close"] > row["resistance"]
    breakdown = row["close"] < row["support"]

    if (
        row["trend_4h"] == "UP"
        and row["trend_1h"] == "UP"
        and 50 <= row["rsi"] <= 68
        and bullish
        and (breakout or support_rejection)
    ):
        return "BUY"

    if (
        row["trend_4h"] == "DOWN"
        and row["trend_1h"] == "DOWN"
        and 32 <= row["rsi"] <= 50
        and bearish
        and (breakdown or resistance_rejection)
    ):
        return "SELL"

    return "WAIT"


def simulate_trade(df, signal_index, side):
    entry_index = signal_index + 1

    if entry_index >= len(df):
        return None

    signal_row = df.iloc[signal_index]
    entry_row = df.iloc[entry_index]

    entry = float(entry_row["open"])
    atr = float(signal_row["atr"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    risk = atr * ATR_MULTIPLIER

    if side == "BUY":
        entry += SPREAD_PRICE
        sl = entry - risk
        tp1 = entry + risk * TP1_R
        tp2 = entry + risk * TP2_R
    else:
        entry -= SPREAD_PRICE
        sl = entry + risk
        tp1 = entry - risk * TP1_R
        tp2 = entry - risk * TP2_R

    result = "OPEN"
    exit_price = None
    exit_time = None
    tp1_hit = False

    for j in range(entry_index, len(df)):
        candle = df.iloc[j]

        high = float(candle["high"])
        low = float(candle["low"])

        if side == "BUY":
            hit_sl = low <= sl
            hit_tp1 = high >= tp1
            hit_tp2 = high >= tp2

            # اگر حد ضرر و سود در یک کندل لمس شوند،
            # حالت محافظه‌کارانه یعنی حد ضرر را مقدم می‌گیریم.
            if hit_sl:
                result = "SL"
                exit_price = sl
                exit_time = candle["openTime"]
                break

            if hit_tp1:
                tp1_hit = True

            if hit_tp2:
                result = "TP2"
                exit_price = tp2
                exit_time = candle["openTime"]
                break

        else:
            hit_sl = high >= sl
            hit_tp1 = low <= tp1
            hit_tp2 = low <= tp2

            if hit_sl:
                result = "SL"
                exit_price = sl
                exit_time = candle["openTime"]
                break

            if hit_tp1:
                tp1_hit = True

            if hit_tp2:
                result = "TP2"
                exit_price = tp2
                exit_time = candle["openTime"]
                break

    if exit_price is None:
        last = df.iloc[-1]
        exit_price = float(last["close"])
        exit_time = last["openTime"]
        result = "END_OF_DATA"

    if side == "BUY":
        pnl = exit_price - entry
    else:
        pnl = entry - exit_price

    pnl -= FEE_PER_TRADE

    return {
        "side": side,
        "signal_time": signal_row["decision_time"],
        "entry_time": entry_row["openTime"],
        "exit_time": exit_time,
        "entry": entry,
        "stop_loss": sl,
        "take_profit_1": tp1,
        "take_profit_2": tp2,
        "exit_price": exit_price,
        "tp1_hit": tp1_hit,
        "result": result,
        "pnl_price": pnl
    }


def main():
    print("\n========== GOLD AI BACKTEST ==========\n")

    df = prepare_data()

    trades = []
    i = 0

    while i < len(df) - 1:
        row = df.iloc[i]
        signal = find_signal(row)

        if signal in ["BUY", "SELL"]:
            trade = simulate_trade(df, i, signal)

            if trade:
                trades.append(trade)

                # تا بسته‌شدن معامله، معامله جدید نمی‌گیریم.
                exit_time = trade["exit_time"]

                future = df.index[
                    df["openTime"] >= exit_time
                ]

                if len(future):
                    i = int(future[-1]) + 1
                else:
                    break
            else:
                i += 1
        else:
            i += 1

    print("Candles:", len(df))
    print("Total trades:", len(trades))

    if not trades:
        print("No trades found.")
        return

    results = pd.DataFrame(trades)

    wins = (results["pnl_price"] > 0).sum()
    losses = (results["pnl_price"] < 0).sum()
    total = len(results)

    win_rate = wins / total * 100

    gross_profit = results.loc[
        results["pnl_price"] > 0, "pnl_price"
    ].sum()

    gross_loss = abs(results.loc[
        results["pnl_price"] < 0, "pnl_price"
    ].sum())

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0 else np.inf
    )

    print("\n========== RESULTS ==========")
    print("Wins:", wins)
    print("Losses:", losses)
    print("Win rate: %.2f%%" % win_rate)
    print("Profit factor:", round(profit_factor, 3))
    print("Total P&L in price units:",
          round(results["pnl_price"].sum(), 3))

    print("\n========== TRADE DETAILS ==========")
    print(results.to_string(index=False))

    output = "backtest_results.csv"
    results.to_csv(output, index=False)

    print("\nSaved:", output)
    print("\nBACKTEST COMPLETED")


if __name__ == "__main__":
    main()
