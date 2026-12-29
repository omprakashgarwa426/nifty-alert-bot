import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# 1. NIFTY TUESDAY EXPIRY GAMMA BLAST CONFIG
# ==========================================
SYMBOL = "^NSEI"
LOT_SIZE = 65
INITIAL_SL = 10.0          # Option SL: 10 pts (approx 35% of Rs 28-30 premium)
COST_LOCK_AT = 15.0        # +15 pts par SL Cost (+2 pts) par shift
COST_LOCK_LVL = 2.0
TRAIL_LOCK_AT = 30.0       # +30 pts par +20 pts profit lock
TRAIL_LOCK_LVL = 20.0
MAX_TARGET = 60.0          # Gamma Blast Runner Target: 60 pts
BROKERAGE_PER_LOT = 50.0

# Squeeze & Breakout Filters
LOOKBACK_CANDLES = 6       # 6 candles = 30 mins consolidation
MAX_BOX_RANGE_PTS = 45.0   # Spot consolidation box <= 45 pts
BODY_RATIO_MIN = 0.65      # Strong breakout candle body >= 65%
CE_RSI_MIN = 60.0
PE_RSI_MAX = 40.0
MAX_TRADES_PER_EXPIRY = 2

# ==========================================
# 2. DATA DOWNLOAD & INDICATORS
# ==========================================
def fetch_and_prepare_data():
    df = yf.download(SYMBOL, period="60d", interval="5m", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_convert("Asia/Kolkata")
    df = df.between_time("09:15", "15:25").copy()

    # 20 EMA
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()

    # RSI (14)
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # Candle Body Ratio
    candle_range = df["High"] - df["Low"]
    body = (df["Close"] - df["Open"]).abs()
    df["Body_Ratio"] = np.where(candle_range > 0, body / candle_range, 0)

    # Consolidation Box High/Low over previous 6 candles (excluding current)
    df["Box_High"] = df["High"].shift(1).rolling(LOOKBACK_CANDLES).max()
    df["Box_Low"] = df["Low"].shift(1).rolling(LOOKBACK_CANDLES).min()
    df["Box_Range"] = df["Box_High"] - df["Box_Low"]

    return df.dropna()

# ==========================================
# 3. EXPIRY GAMMA BACKTEST ENGINE
# ==========================================
def run_gamma_backtest(df):
    trades = []
    # Filter strictly for Tuesdays (weekday == 1)
    expiry_df = df[df.index.weekday == 1]
    grouped = expiry_df.groupby(expiry_df.index.date)

    # High Gamma / Delta effect in final 2 hours of expiry
    EXPIRY_DELTA = 0.70

    for date, day_df in grouped:
        in_trade = False
        trade_type = None
        entry_spot = 0.0
        entry_time = None
        sl_pts = -INITIAL_SL
        max_pts = 0.0
        daily_trades = 0

        for ts, row in day_df.iterrows():
            t_str = ts.strftime("%H:%M")

            # --- MANAGE ACTIVE TRADE ---
            if in_trade:
                if trade_type == "CE":
                    curr_pts = (row["Close"] - entry_spot) * EXPIRY_DELTA
                    high_pts = (row["High"] - entry_spot) * EXPIRY_DELTA
                    low_pts = (row["Low"] - entry_spot) * EXPIRY_DELTA
                else:
                    curr_pts = (entry_spot - row["Close"]) * EXPIRY_DELTA
                    high_pts = (entry_spot - row["Low"]) * EXPIRY_DELTA
                    low_pts = (entry_spot - row["High"]) * EXPIRY_DELTA

                max_pts = max(max_pts, high_pts)

                # Step-by-Step Trailing SL
                if max_pts >= TRAIL_LOCK_AT:
                    sl_pts = max(sl_pts, TRAIL_LOCK_LVL)
                elif max_pts >= COST_LOCK_AT:
                    sl_pts = max(sl_pts, COST_LOCK_LVL)

                exit_pts = None
                exit_reason = None

                if low_pts <= sl_pts:
                    exit_pts = sl_pts
                    exit_reason = "Trailing SL" if sl_pts > 0 else "Initial SL"
                elif high_pts >= MAX_TARGET:
                    exit_pts = MAX_TARGET
                    exit_reason = "Gamma Target"
                elif t_str >= "15:10":
                    exit_pts = curr_pts
                    exit_reason = "Expiry EOD"

                if exit_pts is not None:
                    net_rs = (exit_pts * LOT_SIZE) - BROKERAGE_PER_LOT
                    trades.append({
                        "Date": date,
                        "Type": trade_type,
                        "Entry": entry_time,
                        "Exit": t_str,
                        "Points": round(exit_pts, 2),
                        "Net_Rs": round(net_rs, 2),
                        "Reason": exit_reason
                    })
                    in_trade = False
                continue

            # --- CHECK GAMMA BREAKOUT (13:30 to 14:35) ---
            if daily_trades >= MAX_TRADES_PER_EXPIRY or t_str < "13:30" or t_str > "14:35":
                continue

            squeeze_ok = row["Box_Range"] <= MAX_BOX_RANGE_PTS
            body_ok = row["Body_Ratio"] >= BODY_RATIO_MIN

            if squeeze_ok and body_ok:
                # Bullish Gamma Blast (CE)
                if (row["Close"] > row["Box_High"] and
                    row["Close"] > row["EMA20"] and
                    row["RSI"] >= CE_RSI_MIN):
                    in_trade, trade_type = True, "CE"
                    entry_spot, entry_time = row["Close"], t_str
                    sl_pts, max_pts = -INITIAL_SL, 0.0
                    daily_trades += 1

                # Bearish Gamma Blast (PE)
                elif (row["Close"] < row["Box_Low"] and
                      row["Close"] < row["EMA20"] and
                      row["RSI"] <= PE_RSI_MAX):
                    in_trade, trade_type = True, "PE"
                    entry_spot, entry_time = row["Close"], t_str
                    sl_pts, max_pts = -INITIAL_SL, 0.0
                    daily_trades += 1

    return pd.DataFrame(trades)

# ==========================================
# 4. GENERATE REPORT
# ==========================================
if __name__ == "__main__":
    print("Running Nifty Tuesday Expiry Gamma Blast Backtest (60 Days)...")
    df = fetch_and_prepare_data()
    res = run_gamma_backtest(df)

    if res.empty:
        print("No Gamma Blast setups found in the last 60 days.")
    else:
        total_trades = len(res)
        wins = len(res[res["Net_Rs"] > 0])
        win_rate = (wins / total_trades) * 100
        total_pnl = res["Net_Rs"].sum()
        eq = res["Net_Rs"].cumsum()
        max_dd = (eq - eq.cummax()).min()

        print("\n" + "="*50)
        print("NIFTY EXPIRY GAMMA BLAST (TUESDAY REPORT)")
        print("="*50)
        print(f"Expiry Days Tested : {df[df.index.weekday == 1].index.normalize().nunique()} Tuesdays")
        print(f"Total Trades       : {total_trades}")
        print(f"Win Rate           : {win_rate:.2f}% ({wins}W / {total_trades - wins}L)")
        print(f"Net Profit (1 Lot) : Rs {total_pnl:,.2f} (65 Qty)")
        print(f"Max Drawdown       : Rs {max_dd:,.2f}")
        print("-" * 50)
        print(res.to_string(index=False))
        print("="*50)
