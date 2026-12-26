import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

# --- BANK NIFTY PARAMETERS ---
TICKER = "^NSEBANK"
LOT_SIZE = 30          # Current Bank Nifty Lot Size
SL_POINTS = 35         # Option Premium SL
TARGET_POINTS = 70     # Option Premium Target (1:2 RR)
EMA_GAP_MIN = 60       # Minimum Spot Index EMA Gap (No upper cap)
BODY_RATIO_MIN = 0.60  # Strong Candle Filter (60% Body)
TIME_EXIT_CANDLES = 6  # 30 mins (6 x 5m candles)
BROKERAGE_PER_TRADE = 60.0  # Brokerage + Taxes approx
DELTA_APPROX = 0.50    # ATM Option Delta approximation

def send_telegram(msg):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials missing!")
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": CHAT_ID, "text": msg, "parse_mode": "Markdown"})

def calculate_supertrend(df, period=10, multiplier=3):
    hl2 = (df['High'] + df['Low']) / 2
    tr1 = df['High'] - df['Low']
    tr2 = abs(df['High'] - df['Close'].shift(1))
    tr3 = abs(df['Low'] - df['Close'].shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()

    upperband = hl2 + (multiplier * atr)
    lowerband = hl2 - (multiplier * atr)

    in_uptrend = [True] * len(df)
    for i in range(1, len(df)):
        if df['Close'].iloc[i] > upperband.iloc[i - 1]:
            in_uptrend[i] = True
        elif df['Close'].iloc[i] < lowerband.iloc[i - 1]:
            in_uptrend[i] = False
        else:
            in_uptrend[i] = in_uptrend[i - 1]
            if in_uptrend[i] and lowerband.iloc[i] < lowerband.iloc[i - 1]:
                lowerband.iloc[i] = lowerband.iloc[i - 1]
            if not in_uptrend[i] and upperband.iloc[i] > upperband.iloc[i - 1]:
                upperband.iloc[i] = upperband.iloc[i - 1]

    df['Supertrend_Up'] = in_uptrend
    return df

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def run_backtest():
    df = yf.download(TICKER, period="60d", interval="5m", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    df.index = df.index.tz_convert('Asia/Kolkata')
    
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['RSI'] = calculate_rsi(df['Close'], 14)
    df = calculate_supertrend(df, 10, 3)

    df_15m = df['Close'].resample('15min').last().dropna().to_frame()
    df_15m['EMA20_15m'] = df_15m['Close'].ewm(span=20, adjust=False).mean()
    df_15m['EMA50_15m'] = df_15m['Close'].ewm(span=50, adjust=False).mean()
    df_15m['Trend_15m_Up'] = df_15m['EMA20_15m'] > df_15m['EMA50_15m']
    df['Trend_15m_Up'] = df_15m['Trend_15m_Up'].reindex(df.index, method='ffill')

    trades = []
    trade_logs = []
    in_trade = False
    trade_type = None
    entry_spot = 0
    entry_idx = 0
    entry_time_str = ""

    for i in range(50, len(df)):
        row = df.iloc[i]
        curr_dt = df.index[i]
        curr_time = curr_dt.time()

        if in_trade:
            candles_held = i - entry_idx
            if trade_type == "CE":
                opt_pnl_pts = (row['Close'] - entry_spot) * DELTA_APPROX
                high_pnl_pts = (row['High'] - entry_spot) * DELTA_APPROX
                low_pnl_pts = (row['Low'] - entry_spot) * DELTA_APPROX
            else:
                opt_pnl_pts = (entry_spot - row['Close']) * DELTA_APPROX
                high_pnl_pts = (entry_spot - row['Low']) * DELTA_APPROX
                low_pnl_pts = (entry_spot - row['High']) * DELTA_APPROX

            exit_pts = None
            exit_reason = ""
            if low_pnl_pts <= -SL_POINTS:
                exit_pts = -SL_POINTS
                exit_reason = "SL"
            elif high_pnl_pts >= TARGET_POINTS:
                exit_pts = TARGET_POINTS
                exit_reason = "TGT"
            elif candles_held >= TIME_EXIT_CANDLES or curr_time >= pd.to_datetime("15:15").time():
                exit_pts = opt_pnl_pts
                exit_reason = "TIME"

            if exit_pts is not None:
                net_rupees = (exit_pts * LOT_SIZE) - BROKERAGE_PER_TRADE
                trades.append(net_rupees)
                exit_time_str = curr_dt.strftime("%H:%M")
                status_icon = "✅" if net_rupees > 0 else "❌"
                log_line = f"{status_icon} {entry_time_str} -> {exit_time_str} | {trade_type} | Spot: {entry_spot:.0f} | {exit_reason} | ₹{net_rupees:+.0f}"
                trade_logs.append(log_line)
                in_trade = False
            continue

        if not (pd.to_datetime("10:15").time() <= curr_time <= pd.to_datetime("14:45").time()):
            continue

        candle_range = row['High'] - row['Low']
        if candle_range == 0:
            continue
        body_ratio = abs(row['Close'] - row['Open']) / candle_range
        ema_gap = abs(row['EMA20'] - row['EMA50'])

        # 3-Candle High/Low Breakout levels
        prev_3_high = df['High'].iloc[i-3:i].max()
        prev_3_low = df['Low'].iloc[i-3:i].min()

        # CE Condition (with 3-Candle High Breakout & 60% Body)
        if (row['EMA20'] > row['EMA50'] and ema_gap >= EMA_GAP_MIN and
            row['Supertrend_Up'] and row['Trend_15m_Up'] and
            50 <= row['RSI'] <= 75 and body_ratio >= BODY_RATIO_MIN and
            row['Close'] > row['Open'] and row['Close'] > prev_3_high):
            in_trade = True
            trade_type = "CE"
            entry_spot = row['Close']
            entry_idx = i
            entry_time_str = curr_dt.strftime("%d-%b %H:%M")

        # PE Condition (with 3-Candle Low Breakout & 60% Body)
        elif (row['EMA20'] < row['EMA50'] and ema_gap >= EMA_GAP_MIN and
              not row['Supertrend_Up'] and not row['Trend_15m_Up'] and
              25 <= row['RSI'] <= 45 and body_ratio >= BODY_RATIO_MIN and
              row['Close'] < row['Open'] and row['Close'] < prev_3_low):
            in_trade = True
            trade_type = "PE"
            entry_spot = row['Close']
            entry_idx = i
            entry_time_str = curr_dt.strftime("%d-%b %H:%M")

    total_trades = len(trades)
    wins = len([t for t in trades if t > 0])
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    net_profit = sum(trades)

    summary = (
        f"📊 *BANK NIFTY 60-Day Backtest Report*\n"
        f"⚙️ *Settings:* SL {SL_POINTS} | TGT {TARGET_POINTS} | Gap {EMA_GAP_MIN} | 3-Candle BO\n"
        f"────────────────────\n"
        f"• *Total Trades:* {total_trades}\n"
        f"• *Win Rate:* {win_rate:.2f}%\n"
        f"• *Net Profit (after brok.):* ₹{net_profit:,.2f}\n"
    )
    
    print(summary)
    print("📋 ALL TRADES LOG (Date Entry -> Exit | Type | Spot | Reason | Net P&L):")
    for log in trade_logs:
        print(log)

    recent_trades_text = "\n".join(trade_logs[-20:])
    telegram_msg = f"{summary}\n📋 *Last 20 Trades:*\n`{recent_trades_text}`"
    send_telegram(telegram_msg)

if __name__ == "__main__":
    run_backtest()
