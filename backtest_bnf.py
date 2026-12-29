import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# 1. CONFIGURATION (20,826 STRATEGY + TSL)
# ==========================================
SYMBOL = "^NSEBANK"
LOT_SIZE = 30
INITIAL_SL = 35.0
BASE_TARGET = 70.0
BROKERAGE_PER_LOT = 50.0

# Strategy Filters (Exact match with 20,826 setup)
EMA_GAP_MIN = 60.0
BODY_RATIO_MIN = 0.60
CE_RSI_RANGE = (50, 75)
PE_RSI_RANGE = (25, 45)
SUPERTREND_PERIOD = 10
SUPERTREND_MULT = 3.0

# ==========================================
# 2. DATA DOWNLOAD & INDICATORS
# ==========================================
def calculate_supertrend(df, period=10, multiplier=3.0):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, adjust=False).mean()

    hl2 = (high + low) / 2
    upperband = hl2 + (multiplier * atr)
    lowerband = hl2 - (multiplier * atr)

    in_uptrend = [True] * len(df)
    for i in range(1, len(df)):
        if close.iloc[i] > upperband.iloc[i - 1]:
            in_uptrend[i] = True
        elif close.iloc[i] < lowerband.iloc[i - 1]:
            in_uptrend[i] = False
        else:
            in_uptrend[i] = in_uptrend[i - 1]
            if in_uptrend[i] and lowerband.iloc[i] < lowerband.iloc[i - 1]:
                lowerband.iloc[i] = lowerband.iloc[i - 1]
            if not in_uptrend[i] and upperband.iloc[i] > upperband.iloc[i - 1]:
                upperband.iloc[i] = upperband.iloc[i - 1]

    df["ST_Dir"] = np.where(in_uptrend, 1, -1)
    return df

def fetch_and_prepare_data():
    df_5m = yf.download(SYMBOL, period="60d", interval="5m", progress=False)
    if isinstance(df_5m.columns, pd.MultiIndex):
        df_5m.columns = df_5m.columns.get_level_values(0)
    df_5m.index = df_5m.index.tz_convert("Asia/Kolkata")
    df_5m = df_5m.between_time("09:15", "15:25").copy()

    # 15m Trend
    df_15m = df_5m.resample("15min", origin="start_day", offset="15min").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last"
    }).dropna()
    df_15m["EMA20_15m"] = df_15m["Close"].ewm(span=20, adjust=False).mean()
    df_15m["EMA50_15m"] = df_15m["Close"].ewm(span=50, adjust=False).mean()
    df_15m["Trend_15m"] = np.where(df_15m["EMA20_15m"] > df_15m["EMA50_15m"], 1, -1)
    df_5m["Trend_15m"] = df_15m["Trend_15m"].shift(1).reindex(df_5m.index, method="ffill")

    # 5m Indicators
    df_5m["EMA20"] = df_5m["Close"].ewm(span=20, adjust=False).mean()
    df_5m["EMA50"] = df_5m["Close"].ewm(span=50, adjust=False).mean()
    df_5m = calculate_supertrend(df_5m, SUPERTREND_PERIOD, SUPERTREND_MULT)

    # RSI (14)
    delta = df_5m["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df_5m["RSI"] = 100 - (100 / (1 + rs))

    # Candle Body Ratio
    candle_range = df_5m["High"] - df_5m["Low"]
    body = (df_5m["Close"] - df_5m["Open"]).abs()
    df_5m["Body_Ratio"] = np.where(candle_range > 0, body / candle_range, 0)

    return df_5m.dropna()

# ==========================================
# 3. BACKTEST RUNNER (FIXED vs TRAILING SL)
# ==========================================
def run_simulation(df, use_trailing=False):
    trades = []
    grouped = df.groupby(df.index.date)
    DELTA = 0.50
    max_tgt = 100.0 if use_trailing else BASE_TARGET

    for date, day_df in grouped:
        in_trade = False
        trade_type = None
        entry_spot = 0.0
        sl_pts = -INITIAL_SL
        max_pts = 0.0

        for ts, row in day_df.iterrows():
            t_str = ts.strftime("%H:%M")

            if in_trade:
                if trade_type == "CE":
                    curr_pts = (row["Close"] - entry_spot) * DELTA
                    high_pts = (row["High"] - entry_spot) * DELTA
                    low_pts = (row["Low"] - entry_spot) * DELTA
                else:
                    curr_pts = (entry_spot - row["Close"]) * DELTA
                    high_pts = (entry_spot - row["Low"]) * DELTA
                    low_pts = (entry_spot - row["High"]) * DELTA

                max_pts = max(max_pts, high_pts)

                # Trailing SL Rules
                if use_trailing:
                    if max_pts >= 55.0:
                        sl_pts = max(sl_pts, 40.0)   # Lock +40 pts at +55
                    elif max_pts >= 35.0:
                        sl_pts = max(sl_pts, 2.0)    # Move SL to Cost (+2 pts) at +35

                exit_pts = None
                if low_pts <= sl_pts:
                    exit_pts = sl_pts
                elif high_pts >= max_tgt:
                    exit_pts = max_tgt
                elif t_str >= "15:15":
                    exit_pts = curr_pts

                if exit_pts is not None:
                    net_rs = (exit_pts * LOT_SIZE) - BROKERAGE_PER_LOT
                    trades.append(net_rs)
                    in_trade = False
                continue

            # Entry Check (09:25 to 14:45)
            if t_str < "09:25" or t_str > "14:45":
                continue

            ema_gap = abs(row["EMA20"] - row["EMA50"])
            if ema_gap < EMA_GAP_MIN or row["Body_Ratio"] < BODY_RATIO_MIN:
                continue

            # CE Entry
            if (row["ST_Dir"] == 1 and row["Trend_15m"] == 1 and
                row["EMA20"] > row["EMA50"] and row["Close"] > row["EMA20"] and
                row["Close"] > row["Open"] and CE_RSI_RANGE[0] <= row["RSI"] <= CE_RSI_RANGE[1]):
                in_trade, trade_type = True, "CE"
                entry_spot, sl_pts, max_pts = row["Close"], -INITIAL_SL, 0.0

            # PE Entry
            elif (row["ST_Dir"] == -1 and row["Trend_15m"] == -1 and
                  row["EMA20"] < row["EMA50"] and row["Close"] < row["EMA20"] and
                  row["Close"] < row["Open"] and PE_RSI_RANGE[0] <= row["RSI"] <= PE_RSI_RANGE[1]):
                in_trade, trade_type = True, "PE"
                entry_spot, sl_pts, max_pts = row["Close"], -INITIAL_SL, 0.0

    s = pd.Series(trades)
    wins = len(s[s > 0])
    win_rate = (wins / len(s)) * 100 if len(s) > 0 else 0
    eq = s.cumsum()
    max_dd = (eq - eq.cummax()).min() if len(s) > 0 else 0
    return len(s), win_rate, s.sum(), max_dd

# ==========================================
# 4. PRINT COMPARISON
# ==========================================
if __name__ == "__main__":
    print("Running Bank Nifty 60-Day Comparison...")
    df = fetch_and_prepare_data()

    t1, wr1, pnl1, dd1 = run_simulation(df, use_trailing=False)
    t2, wr2, pnl2, dd2 = run_simulation(df, use_trailing=True)

    print("\n" + "="*54)
    print("BANK NIFTY (20K STRATEGY): FIXED vs TRAILING SL")
    print("="*54)
    print(f"1. FIXED (35 SL / 70 TGT)")
    print(f"   Trades: {t1} | Win Rate: {wr1:.2f}% | Net PnL: Rs {pnl1:,.2f} | Max DD: Rs {dd1:,.2f}")
    print("-" * 54)
    print(f"2. TRAILING SL (+35 -> Cost, +55 -> +40, 100 TGT)")
    print(f"   Trades: {t2} | Win Rate: {wr2:.2f}% | Net PnL: Rs {pnl2:,.2f} | Max DD: Rs {dd2:,.2f}")
    print("="*54)
