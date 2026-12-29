import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# 1. STRICT BANK NIFTY PRO-COMBO CONFIG
# ==========================================
SYMBOL = "^NSEBANK"
LOT_SIZE = 30
INITIAL_SL = 40.0          # Option SL: 40 pts (Spike protection)
LOCK_PROFIT_AT = 70.0      # +70 pts par +55 pts profit lock
LOCKED_SL_LEVEL = 55.0
MAX_TARGET = 220.0         # Max Target: 220 pts
BROKERAGE_PER_LOT = 50.0

# Strict Filters for Bank Nifty
ADX_THRESHOLD = 25         # Strong momentum only
EMA_GAP_MIN = 120.0        # Eliminates sideways chop on 50k+ index
ORB_BUFFER_PTS = 25.0      # Spot buffer above/below ORB High/Low
BODY_RATIO_MIN = 0.65      # Strong conviction candle
CE_RSI_RANGE = (55, 75)
PE_RSI_RANGE = (25, 45)
MAX_TRADES_PER_DAY = 2     # Prevents over-trading

SCALE_UP_PROFIT = 10000.0  # Rs 10,000 profit ke baad 2 lots

# ==========================================
# 2. DATA DOWNLOAD & INDICATORS
# ==========================================
def fetch_and_prepare_data():
    df_5m = yf.download(SYMBOL, period="60d", interval="5m", progress=False)
    if isinstance(df_5m.columns, pd.MultiIndex):
        df_5m.columns = df_5m.columns.get_level_values(0)
    df_5m.index = df_5m.index.tz_convert("Asia/Kolkata")
    df_5m = df_5m.between_time("09:15", "15:25").copy()

    # 15m Resampling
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

    # RSI (14)
    delta = df_5m["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df_5m["RSI"] = 100 - (100 / (1 + rs))

    # ADX (14)
    high, low, close = df_5m["High"], df_5m["Low"], df_5m["Close"]
    plus_dm = high.diff()
    minus_dm = low.diff()
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm > 0] = 0
    minus_dm = minus_dm.abs()

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    plus_di = 100 * (plus_dm.rolling(14).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    df_5m["ADX"] = dx.rolling(14).mean()

    # Candle Body Ratio
    candle_range = df_5m["High"] - df_5m["Low"]
    body = (df_5m["Close"] - df_5m["Open"]).abs()
    df_5m["Body_Ratio"] = np.where(candle_range > 0, body / candle_range, 0)

    return df_5m.dropna()

# ==========================================
# 3. STRICT BACKTEST ENGINE
# ==========================================
def run_backtest(df):
    trades = []
    grouped = df.groupby(df.index.date)

    for date, day_df in grouped:
        if len(day_df) < 10:
            continue

        orb_candles = day_df.between_time("09:15", "09:25")
        if len(orb_candles) < 3:
            continue
        orb_high = orb_candles["High"].max()
        orb_low = orb_candles["Low"].min()
        orb_traded = False
        daily_trades = 0

        in_trade = False
        trade_type = None
        engine_used = None
        entry_spot = 0.0
        entry_time = None
        sl_pts = -INITIAL_SL
        max_pts_reached = 0.0
        DELTA = 0.50

        for ts, row in day_df.iterrows():
            t_str = ts.strftime("%H:%M")

            # --- MANAGE ACTIVE TRADE ---
            if in_trade:
                if trade_type == "CE":
                    current_opt_pts = (row["Close"] - entry_spot) * DELTA
                    high_opt_pts = (row["High"] - entry_spot) * DELTA
                    low_opt_pts = (row["Low"] - entry_spot) * DELTA
                else:
                    current_opt_pts = (entry_spot - row["Close"]) * DELTA
                    high_opt_pts = (entry_spot - row["Low"]) * DELTA
                    low_opt_pts = (entry_spot - row["High"]) * DELTA

                max_pts_reached = max(max_pts_reached, high_opt_pts)

                if max_pts_reached >= LOCK_PROFIT_AT:
                    sl_pts = max(sl_pts, LOCKED_SL_LEVEL)

                exit_reason = None
                exit_pts = current_opt_pts

                if low_opt_pts <= sl_pts:
                    exit_reason = "Trailing SL" if sl_pts > 0 else "Initial SL"
                    exit_pts = sl_pts
                elif high_opt_pts >= MAX_TARGET:
                    exit_reason = "Max Target"
                    exit_pts = MAX_TARGET
                elif t_str >= "15:15":
                    exit_reason = "EOD Exit"
                    exit_pts = current_opt_pts

                if exit_reason:
                    trades.append({
                        "Date": date,
                        "Engine": engine_used,
                        "Type": trade_type,
                        "Entry_Time": entry_time,
                        "Exit_Time": t_str,
                        "Points": round(exit_pts, 2),
                        "Reason": exit_reason
                    })
                    in_trade = False
                continue

            # --- CHECK NEW ENTRY ---
            if daily_trades >= MAX_TRADES_PER_DAY or t_str < "09:30" or t_str > "14:30":
                continue

            ema_gap = abs(row["EMA20"] - row["EMA50"])
            adx_ok = row["ADX"] >= ADX_THRESHOLD
            body_ok = row["Body_Ratio"] >= BODY_RATIO_MIN

            # ENGINE 1: Strict 15-Min ORB Breakout with Spot Buffer (09:30 to 10:45)
            if not orb_traded and "09:30" <= t_str <= "10:45" and body_ok and adx_ok:
                if row["Close"] > (orb_high + ORB_BUFFER_PTS) and row["Trend_15m"] == 1 and CE_RSI_RANGE[0] <= row["RSI"] <= CE_RSI_RANGE[1]:
                    in_trade, trade_type, engine_used = True, "CE", "ORB"
                    entry_spot, entry_time = row["Close"], t_str
                    sl_pts, max_pts_reached, orb_traded = -INITIAL_SL, 0.0, True
                    daily_trades += 1
                    continue
                elif row["Close"] < (orb_low - ORB_BUFFER_PTS) and row["Trend_15m"] == -1 and PE_RSI_RANGE[0] <= row["RSI"] <= PE_RSI_RANGE[1]:
                    in_trade, trade_type, engine_used = True, "PE", "ORB"
                    entry_spot, entry_time = row["Close"], t_str
                    sl_pts, max_pts_reached, orb_traded = -INITIAL_SL, 0.0, True
                    daily_trades += 1
                    continue

            # ENGINE 2: Strict Trend Continuation (10:15 to 14:30)
            if "10:15" <= t_str <= "14:30" and adx_ok and ema_gap >= EMA_GAP_MIN and body_ok:
                if (row["EMA20"] > row["EMA50"] and row["Trend_15m"] == 1 and
                    row["Close"] > row["EMA20"] and row["Close"] > row["Open"] and
                    CE_RSI_RANGE[0] <= row["RSI"] <= CE_RSI_RANGE[1]):
                    in_trade, trade_type, engine_used = True, "CE", "TREND"
                    entry_spot, entry_time = row["Close"], t_str
                    sl_pts, max_pts_reached = -INITIAL_SL, 0.0
                    daily_trades += 1
                elif (row["EMA20"] < row["EMA50"] and row["Trend_15m"] == -1 and
                      row["Close"] < row["EMA20"] and row["Close"] < row["Open"] and
                      PE_RSI_RANGE[0] <= row["RSI"] <= PE_RSI_RANGE[1]):
                    in_trade, trade_type, engine_used = True, "PE", "TREND"
                    entry_spot, entry_time = row["Close"], t_str
                    sl_pts, max_pts_reached = -INITIAL_SL, 0.0
                    daily_trades += 1

    return pd.DataFrame(trades)

# ==========================================
# 4. GENERATE REPORT
# ==========================================
if __name__ == "__main__":
    print("Fetching 60-day Bank Nifty data (STRICT MODE)...")
    df = fetch_and_prepare_data()
    res = run_backtest(df)

    if res.empty:
        print("No trades generated with strict filters.")
    else:
        total_trades = len(res)
        wins = len(res[res["Points"] > 0])
        win_rate = (wins / total_trades) * 100

        res["Flat_Net_Rs"] = (res["Points"] * LOT_SIZE) - BROKERAGE_PER_LOT
        flat_total_profit = res["Flat_Net_Rs"].sum()

        cum_profit = 0.0
        scaled_profits = []
        for pts in res["Points"]:
            lots = 2 if cum_profit >= SCALE_UP_PROFIT else 1
            pnl = (pts * LOT_SIZE * lots) - (BROKERAGE_PER_LOT * lots)
            cum_profit += pnl
            scaled_profits.append(pnl)
        res["Scaled_Net_Rs"] = scaled_profits
        scaled_total_profit = res["Scaled_Net_Rs"].sum()

        equity = res["Flat_Net_Rs"].cumsum()
        max_dd = (equity - equity.cummax()).min()

        orb_pnl = res[res["Engine"] == "ORB"]["Flat_Net_Rs"].sum()
        trend_pnl = res[res["Engine"] == "TREND"]["Flat_Net_Rs"].sum()

        print("\n" + "="*48)
        print("BANK NIFTY STRICT PRO-COMBO (60-DAY REPORT)")
        print("="*48)
        print(f"Total Trades      : {total_trades}")
        print(f"Win Rate          : {win_rate:.2f}% ({wins}W / {total_trades - wins}L)")
        print(f"ORB Engine PnL    : Rs {orb_pnl:,.2f} ({len(res[res['Engine']=='ORB'])} trades)")
        print(f"Trend Engine PnL  : Rs {trend_pnl:,.2f} ({len(res[res['Engine']=='TREND'])} trades)")
        print("-" * 48)
        print(f"Flat 1-Lot Profit : Rs {flat_total_profit:,.2f}")
        print(f"Smart Scaled PnL  : Rs {scaled_total_profit:,.2f} (2 lots after 10k)")
        print(f"Max Drawdown (1L) : Rs {max_dd:,.2f}")
        print("="*48)
