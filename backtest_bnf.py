import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# 1. CONFIGURATION (BANK NIFTY WINNER SETUP)
# ==========================================
SYMBOL = "^NSEBANK"
LOT_SIZE = 30
INITIAL_SL = 35.0          # Option SL: 35 pts
TARGET_PTS = 70.0          # Option Target: 70 pts (1:2 RR)
BROKERAGE_PER_LOT = 50.0   # Per trade round-trip brokerage + taxes

# Strategy Filters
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
# 3. BACKTEST EXECUTION
# ==========================================
def run_backtest(df):
    trades = []
    grouped = df.groupby(df.index.date)
    DELTA = 0.50

    for date, day_df in grouped:
        in_trade = False
        trade_type = None
        entry_spot = 0.0
        entry_time = None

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

                exit_pts = None
                exit_reason = None

                if low_pts <= -INITIAL_SL:
                    exit_pts = -INITIAL_SL
                    exit_reason = "SL Hit"
                elif high_pts >= TARGET_PTS:
                    exit_pts = TARGET_PTS
                    exit_reason = "Target Hit"
                elif t_str >= "15:15":
                    exit_pts = curr_pts
                    exit_reason = "EOD Exit"

                if exit_pts is not None:
                    net_rs = (exit_pts * LOT_SIZE) - BROKERAGE_PER_LOT
                    trades.append({
                        "Date": date,
                        "Type": trade_type,
                        "Entry_Time": entry_time,
                        "Exit_Time": t_str,
                        "Points": round(exit_pts, 2),
                        "Net_Rs": round(net_rs, 2),
                        "Reason": exit_reason
                    })
                    in_trade = False
                continue

            # Entry Window (09:25 to 14:45)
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
                entry_spot, entry_time = row["Close"], t_str

            # PE Entry
            elif (row["ST_Dir"] == -1 and row["Trend_15m"] == -1 and
                  row["EMA20"] < row["EMA50"] and row["Close"] < row["EMA20"] and
                  row["Close"] < row["Open"] and PE_RSI_RANGE[0] <= row["RSI"] <= PE_RSI_RANGE[1]):
                in_trade, trade_type = True, "PE"
                entry_spot, entry_time = row["Close"], t_str

    return pd.DataFrame(trades)

# ==========================================
# 4. REPORT OUTPUT
# ==========================================
if __name__ == "__main__":
    print("Fetching 60-day Bank Nifty data...")
    df = fetch_and_prepare_data()
    res = run_backtest(df)

    if res.empty:
        print("No trades generated.")
    else:
        total_trades = len(res)
        wins = len(res[res["Net_Rs"] > 0])
        win_rate = (wins / total_trades) * 100
        total_pnl = res["Net_Rs"].sum()
        eq = res["Net_Rs"].cumsum()
        max_dd = (eq - eq.cummax()).min()

        print("\n" + "="*48)
        print("BANK NIFTY FINAL STRATEGY (60-DAY REPORT)")
        print("="*48)
        print(f"Total Trades   : {total_trades}")
        print(f"Win Rate       : {win_rate:.2f}% ({wins}W / {total_trades - wins}L)")
        print(f"Net Profit     : Rs {total_pnl:,.2f} (1 Lot = 30 Qty)")
        print(f"Max Drawdown   : Rs {max_dd:,.2f}")
        print("="*48)
