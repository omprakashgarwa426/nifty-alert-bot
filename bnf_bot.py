import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

# Telegram Setup
BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

def send_telegram(msg):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials missing!")
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": msg, "parse_mode": "Markdown"}
    requests.post(url, json=payload)

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_supertrend(df, period=10, multiplier=3):
    hl2 = (df['High'] + df['Low']) / 2
    tr1 = df['High'] - df['Low']
    tr2 = (df['High'] - df['Close'].shift(1)).abs()
    tr3 = (df['Low'] - df['Close'].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, adjust=False).mean()

    upperband = hl2 + (multiplier * atr)
    lowerband = hl2 - (multiplier * atr)
    supertrend = [True] * len(df)

    for i in range(1, len(df)):
        curr_close = df['Close'].iloc[i]
        prev_upper = upperband.iloc[i-1]
        prev_lower = lowerband.iloc[i-1]

        if curr_close > prev_upper:
            supertrend[i] = True
        elif curr_close < prev_lower:
            supertrend[i] = False
        else:
            supertrend[i] = supertrend[i-1]
            if supertrend[i] and lowerband.iloc[i] < prev_lower:
                lowerband.iloc[i] = prev_lower
            if not supertrend[i] and upperband.iloc[i] > prev_upper:
                upperband.iloc[i] = prev_upper
    return supertrend

def run_bot():
    ist = timezone(timedelta(hours=5, minutes=30))
    now = datetime.now(ist)
    current_time = now.time()

    # Trading Window: 10:15 AM to 2:45 PM IST
    start_time = datetime.strptime("10:15", "%H:%M").time()
    end_time = datetime.strptime("14:45", "%H:%M").time()

    if now.weekday() >= 5 or not (start_time <= current_time <= end_time):
        print(f"Outside trading hours: {now.strftime('%H:%M IST')}")
        return

    # Fetch 5m and 15m data for Bank Nifty
    df_5m = yf.download("^NSEBANK", period="5d", interval="5m", progress=False)
    df_15m = yf.download("^NSEBANK", period="5d", interval="15m", progress=False)

    if df_5m.empty or df_15m.empty:
        print("Failed to fetch data")
        return

    # Flatten MultiIndex columns if present
    if isinstance(df_5m.columns, pd.MultiIndex):
        df_5m.columns = df_5m.columns.get_level_values(0)
    if isinstance(df_15m.columns, pd.MultiIndex):
        df_15m.columns = df_15m.columns.get_level_values(0)

    # 15m Indicators (EMA 20 & 50)
    df_15m['EMA20'] = df_15m['Close'].ewm(span=20, adjust=False).mean()
    df_15m['EMA50'] = df_15m['Close'].ewm(span=50, adjust=False).mean()
    last_15m = df_15m.iloc[-2]  # Last closed 15m candle
    trend_15m_up = last_15m['EMA20'] > last_15m['EMA50']
    trend_15m_down = last_15m['EMA20'] < last_15m['EMA50']

    # 5m Indicators
    df_5m['EMA20'] = df_5m['Close'].ewm(span=20, adjust=False).mean()
    df_5m['EMA50'] = df_5m['Close'].ewm(span=50, adjust=False).mean()
    df_5m['RSI'] = calculate_rsi(df_5m['Close'], 14)
    df_5m['ST_Bull'] = calculate_supertrend(df_5m, 10, 3)

    # Check last completed 5m candle
    candle = df_5m.iloc[-2]
    spot = float(candle['Close'])
    open_p = float(candle['Open'])
    high_p = float(candle['High'])
    low_p = float(candle['Low'])
    ema20 = float(candle['EMA20'])
    ema50 = float(candle['EMA50'])
    rsi = float(candle['RSI'])
    st_bull = bool(candle['ST_Bull'])

    candle_range = high_p - low_p
    body_size = abs(spot - open_p)
    body_ratio = (body_size / candle_range) if candle_range > 0 else 0
    ema_gap = abs(ema20 - ema50)

    # ATM Strike (rounded to nearest 100)
    atm_strike = round(spot / 100) * 100

    # Signal Conditions
    ce_signal = (
        spot > open_p and
        body_ratio >= 0.60 and
        ema20 > ema50 and
        ema_gap >= 60 and
        st_bull and
        trend_15m_up and
        (50 <= rsi <= 75)
    )

    pe_signal = (
        spot < open_p and
        body_ratio >= 0.60 and
        ema20 < ema50 and
        ema_gap >= 60 and
        (not st_bull) and
        trend_15m_down and
        (25 <= rsi <= 45)
    )

    if ce_signal or pe_signal:
        opt_type = "CE 🟢" if ce_signal else "PE 🔴"
        msg = (
            f"🚨 *BANK NIFTY ALERT* 🚨\n\n"
            f"📊 *Setup:* {atm_strike} {opt_type}\n"
            f"💰 *Spot Price:* {spot:.2f}\n"
            f"🎯 *Option Target:* +70 pts\n"
            f"🛑 *Option SL:* -35 pts\n"
            f"⏳ *Time Exit:* 30 mins (6 candles)\n"
            f"📦 *Lot Size:* 30 qty\n\n"
            f"📈 *RSI:* {rsi:.1f} | *EMA Gap:* {ema_gap:.1f}"
        )
        send_telegram(msg)
        print(f"Alert sent: {atm_strike} {opt_type}")
    else:
        print(f"No setup at {now.strftime('%H:%M IST')} | Spot: {spot:.2f}, RSI: {rsi:.1f}, Gap: {ema_gap:.1f}")

if __name__ == "__main__":
    run_bot()
