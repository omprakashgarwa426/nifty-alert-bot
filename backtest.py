import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np

# Telegram Credentials from GitHub Secrets
BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

def send_telegram(msg):
    if BOT_TOKEN and CHAT_ID:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
        try:
            requests.post(url, json={"chat_id": CHAT_ID, "text": msg, "parse_mode": "Markdown"}, timeout=10)
        except Exception as e:
            print("Telegram error:", e)
    print(msg)

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_adx(df, period=14):
    high, low, close = df['High'], df['Low'], df['Close']
    plus_dm = high.diff()
    minus_dm = low.diff()
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm > 0] = 0
    minus_dm = abs(minus_dm)

    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)

    atr = tr.rolling(period).mean()
    plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
    dx = (abs(plus_di - minus_di) / abs(plus_di + minus_di)) * 100
    return dx.rolling(period).mean()

def calculate_supertrend(df, period=10, multiplier=3):
    hl2 = (df['High'] + df['Low']) / 2
    tr = pd.concat([
        df['High'] - df['Low'],
        abs(df['High'] - df['Close'].shift(1)),
        abs(df['Low'] - df['Close'].shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()

    upperband = hl2 + (multiplier * atr)
    lowerband = hl2 - (multiplier * atr)

    supertrend = [True] * len(df)
    for i in range(1, len(df)):
        if df['Close'].iloc[i] > upperband.iloc[i-1]:
            supertrend[i] = True
        elif df['Close'].iloc[i] < lowerband.iloc[i-1]:
            supertrend[i] = False
        else:
            supertrend[i] = supertrend[i-1]
            if supertrend[i] and lowerband.iloc[i] < lowerband.iloc[i-1]:
                lowerband.iloc[i] = lowerband.iloc[i-1]
            if not supertrend[i] and upperband.iloc[i] > upperband.iloc[i-1]:
                upperband.iloc[i] = upperband.iloc[i-1]
    return supertrend

def run_backtest():
    # 1. Fetch 5m Nifty Spot Data
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Timezone adjustment to IST
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata')
    else:
        df.index = df.index.tz_convert('Asia/Kolkata')

    # 2. 15m Data for Higher Timeframe Trend
    df_15m = df.resample('15min').agg({
        'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'
    }).dropna()
    df_15m['EMA20_15m'] = df_15m['Close'].ewm(span=20, adjust=False).mean()
    df_15m['EMA50_15m'] = df_15m['Close'].ewm(span=50, adjust=False).mean()
    df_15m['Trend_15m'] = np.where(df_15m['EMA20_15m'] > df_15m['EMA50_15m'], 1, -1)

    df['Trend_15m'] = df_15m['Trend_15m'].reindex(df.index, method='ffill')

    # 3. 5m Indicators (Original Pro-Combo Setup)
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA_Gap'] = abs(df['EMA20'] - df['EMA50'])
    df['RSI'] = calculate_rsi(df['Close'], 14)
    df['ADX'] = calculate_adx(df, 14)
    df['Supertrend'] = calculate_supertrend(df, 10, 3)

    # Candle Body Ratio
    candle_range = df['High'] - df['Low']
    body_size = abs(df['Close'] - df['Open'])
    df['Body_Ratio'] = np.where(candle_range > 0, body_size / candle_range, 0)

    # 3-Candle Swing High/Low
    df['Swing_High'] = df['High'].shift(1).rolling(3).max()
    df['Swing_Low'] = df['Low'].shift(1).rolling(3).min()

    # Backtest Variables (Original Pro-Combo Trailing SL Setup)
    base_qty = 65
    brokerage_per_trade = 50
    sl_pts = 15.0
    trail_trigger = 28.0
    trail_lock = 22.0
    max_target = 90.0
    max_hold_candles = 6  # 30 mins
    delta = 0.50          # ATM Option Delta approximation

    trades = []
    in_trade = False
    trade_type = None
    entry_price = 0.0
    entry_idx = 0
    highest_pts = 0.0
    sl_level = 0.0
    current_date = None
    orb_high = None
    orb_low = None
    orb_done_today = False
    cumulative_profit = 0.0
    flat_profit = 0.0

    for i in range(50, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        date_str = ts.strftime('%Y-%m-%d')
        time_str = ts.strftime('%H:%M')

        # Reset Daily ORB Levels
        if date_str != current_date:
            current_date = date_str
            orb_high = None
            orb_low = None
            orb_done_today = False
            if in_trade:
                in_trade = False

        # Capture 9:15 - 9:30 AM Opening Range
        if "09:15" <= time_str <= "09:25":
            orb_high = row['High'] if orb_high is None else max(orb_high, row['High'])
            orb_low = row['Low'] if orb_low is None else min(orb_low, row['Low'])
            continue

        # Manage Active Trade (Trailing SL + Max Target + Time Exit)
        if in_trade:
            candles_held = i - entry_idx
            if trade_type == "CE":
                fav_pts = (row['High'] - entry_price) * delta
                adv_pts = (row['Low'] - entry_price) * delta
                close_pts = (row['Close'] - entry_price) * delta
            else:
                fav_pts = (entry_price - row['Low']) * delta
                adv_pts = (entry_price - row['High']) * delta
                close_pts = (entry_price - row['Close']) * delta

            highest_pts = max(highest_pts, fav_pts)

            # Trailing Stop-Loss Update
            if highest_pts >= trail_trigger:
                sl_level = max(sl_level, trail_lock)

            exit_pts = None
            exit_reason = ""

            if adv_pts <= sl_level:
                exit_pts = sl_level
                exit_reason = "Trail Lock (+22)" if sl_level > 0 else "SL Hit (-15)"
            elif fav_pts >= max_target:
                exit_pts = max_target
                exit_reason = "Max Target (+90)"
            elif candles_held >= max_hold_candles or time_str >= "15:15":
                exit_pts = close_pts
                exit_reason = "Time Exit"

            if exit_pts is not None:
                lots = 2 if cumulative_profit >= 10000 else 1
                qty = base_qty * lots
                net_pnl = (exit_pts * qty) - (brokerage_per_trade * lots)
                flat_pnl = (exit_pts * base_qty) - brokerage_per_trade
                cumulative_profit += net_pnl
                flat_profit += flat_pnl
                trades.append({
                    "Date": date_str, "Time": time_str, "Type": trade_type,
                    "Lots": lots, "Pts": round(exit_pts, 2), "PnL": round(net_pnl, 2),
                    "Reason": exit_reason
                })
                in_trade = False
            continue

        # Original Pro-Combo Entry Window (09:30 AM to 02:45 PM, avoiding 13:55)
        if not ("09:30" <= time_str <= "14:45") or time_str == "13:55":
            continue

        # Common Quality Filter
        if row['Body_Ratio'] < 0.60:
            continue

        # ENGINE 1: 15m ORB (09:30 AM to 10:15 AM)
        if "09:30" <= time_str <= "10:15" and not orb_done_today and orb_high and orb_low:
            if row['Close'] > orb_high and row['Supertrend'] and (50 <= row['RSI'] <= 75):
                in_trade = True
                trade_type = "CE"
                entry_price = row['Close']
                entry_idx = i
                highest_pts = 0.0
                sl_level = -sl_pts
                orb_done_today = True
                continue
            elif row['Close'] < orb_low and not row['Supertrend'] and (25 <= row['RSI'] <= 46):
                in_trade = True
                trade_type = "PE"
                entry_price = row['Close']
                entry_idx = i
                highest_pts = 0.0
                sl_level = -sl_pts
                orb_done_today = True
                continue

        # ENGINE 2: Day Trend Continuation (10:15 AM to 02:45 PM)
        if "10:15" <= time_str <= "14:45" and row['EMA_Gap'] >= 14.0 and row['ADX'] >= 19:
            # CE Condition
            if (row['EMA20'] > row['EMA50'] and row['Trend_15m'] == 1 and
                row['Supertrend'] and row['Close'] > row['Swing_High'] and
                (50 <= row['RSI'] <= 75)):
                in_trade = True
                trade_type = "CE"
                entry_price = row['Close']
                entry_idx = i
                highest_pts = 0.0
                sl_level = -sl_pts

            # PE Condition
            elif (row['EMA20'] < row['EMA50'] and row['Trend_15m'] == -1 and
                  not row['Supertrend'] and row['Close'] < row['Swing_Low'] and
                  (25 <= row['RSI'] <= 46)):
                in_trade = True
                trade_type = "PE"
                entry_price = row['Close']
                entry_idx = i
                highest_pts = 0.0
                sl_level = -sl_pts

    # Summary & Exit Breakdown Calculation
    total_trades = len(trades)
    wins = sum(1 for t in trades if t['PnL'] > 0)
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0

    max_target_hits = sum(1 for t in trades if t['Reason'] == "Max Target (+90)")
    trail_lock_hits = sum(1 for t in trades if t['Reason'] == "Trail Lock (+22)")
    sl_hits = sum(1 for t in trades if t['Reason'] == "SL Hit (-15)")
    time_exits = sum(1 for t in trades if t['Reason'] == "Time Exit")

    report = (
        f"📊 *Nifty Pro-Combo (Restored Baseline + Exit Stats)*\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🔹 *Total Trades:* {total_trades}\n"
        f"🔹 *Win Rate:* {win_rate:.2f}% ({wins}W / {total_trades - wins}L)\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🎯 *Exit Breakdown:*\n"
        f"  • Max Target (+90 pts): *{max_target_hits}*\n"
        f"  • Trail Lock (+22 pts): *{trail_lock_hits}*\n"
        f"  • SL Hit (-15 pts): *{sl_hits}*\n"
        f"  • Time Exit (30m): *{time_exits}*\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"💵 *Flat 1-Lot Profit:* ₹{flat_profit:,.2f}\n"
        f"💰 *Smart Scaled Profit:* ₹{cumulative_profit:,.2f}"
    )
    send_telegram(report)

if __name__ == "__main__":
    run_backtest()
