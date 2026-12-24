import os
import datetime
import pytz
import requests
import yfinance as yf
import pandas as pd
import numpy as np

# Telegram Secrets
BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

# Final Locked Strategy Parameters (#17 Backtest: 59.00% Win Rate)
MIN_EMA_GAP = 15.0
MIN_BODY_RATIO = 0.60
LOT_SIZE = 65
OPTION_SL = 15
OPTION_TARGET = 30

def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials missing!")
        return
    url = "https://api.telegram.org/bot" + str(BOT_TOKEN) + "/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": message, "parse_mode": "Markdown"}
    try:
        requests.post(url, json=payload, timeout=10)
    except Exception as e:
        print(f"Telegram error: {e}")

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -1 * delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def add_supertrend(df, period=10, multiplier=3):
    high = df['High']
    low = df['Low']
    close = df['Close']
    
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    
    hl2 = (high + low) / 2
    upperband = hl2 + (multiplier * atr)
    lowerband = hl2 - (multiplier * atr)
    
    st_dir = [1] * len(df)
    final_ub = upperband.copy()
    final_lb = lowerband.copy()
    
    for i in range(1, len(df)):
        if close.iloc[i-1] <= final_ub.iloc[i-1]:
            final_ub.iloc[i] = min(upperband.iloc[i], final_ub.iloc[i-1])
        else:
            final_ub.iloc[i] = upperband.iloc[i]
            
        if close.iloc[i-1] >= final_lb.iloc[i-1]:
            final_lb.iloc[i] = max(lowerband.iloc[i], final_lb.iloc[i-1])
        else:
            final_lb.iloc[i] = lowerband.iloc[i]
            
        if st_dir[i-1] == 1 and close.iloc[i] < final_lb.iloc[i]:
            st_dir[i] = -1
        elif st_dir[i-1] == -1 and close.iloc[i] > final_ub.iloc[i]:
            st_dir[i] = 1
        else:
            st_dir[i] = st_dir[i-1]
            
    df['ST_DIR'] = st_dir
    return df

def run_bot():
    ist = pytz.timezone("Asia/Kolkata")
    now = datetime.datetime.now(ist)
    current_time = now.strftime("%H:%M")

    # Trading Window: 10:15 AM to 2:45 PM IST (Skip 1:55 PM spike)
    in_hours = ((now.hour == 10 and now.minute >= 15) or 
                (11 <= now.hour <= 13) or 
                (now.hour == 14 and now.minute <= 45))
    is_skip_spike = (now.hour == 13 and 55 <= now.minute <= 59)

    if not in_hours or is_skip_spike:
        print(f"Outside trading window: {current_time} IST")
        return

    # Fetch 5-minute Nifty data
    df = yf.download("^NSEI", period="5d", interval="5m", progress=False)
    if df.empty or len(df) < 60:
        print("Not enough data fetched.")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = df.index.tz_convert(ist)

    # 5-Minute Indicators
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["RSI"] = calculate_rsi(df["Close"], 14)
    df = add_supertrend(df, period=10, multiplier=3)

    # 15-Minute Completed Candle Trend Filter
    df_15m = df.resample('15min', offset='15min').agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last'
    }).dropna()

    df_15m['EMA20_15M'] = df_15m['Close'].ewm(span=20, adjust=False).mean()
    df_15m['EMA50_15M'] = df_15m['Close'].ewm(span=50, adjust=False).mean()
    df_15m['TREND_15M'] = np.where(df_15m['EMA20_15M'] > df_15m['EMA50_15M'], 1, -1)
    df_15m['TREND_15M_COMPLETED'] = df_15m['TREND_15M'].shift(1)
    df = pd.merge_asof(df, df_15m[['TREND_15M_COMPLETED']], left_index=True, right_index=True, direction='backward')

    # Last completed 5-min candle (-2) and previous 3 candles (-5:-2)
    curr = df.iloc[-2]
    prev_3 = df.iloc[-5:-2]
    candle_ts = df.index[-2]
    candle_time = candle_ts.strftime("%H:%M")

    if candle_ts.hour == 13 and candle_ts.minute == 55:
        print("[13:55] Skipped: 1:55 PM spike filter.")
        return

    if pd.isna(curr['TREND_15M_COMPLETED']):
        print("15m trend data unavailable.")
        return

    open_p = float(curr["Open"])
    high_p = float(curr["High"])
    low_p = float(curr["Low"])
    close_p = float(curr["Close"])
    ema20 = float(curr["EMA20"])
    ema50 = float(curr["EMA50"])
    rsi = float(curr["RSI"])
    st_dir = int(curr["ST_DIR"])
    trend_15m = int(curr["TREND_15M_COMPLETED"])

    # Filter 1: EMA Gap >= 15
    ema_gap = abs(ema20 - ema50)
    if ema_gap < MIN_EMA_GAP:
        print(f"[{candle_time}] Skipped: EMA Gap {ema_gap:.2f} < {MIN_EMA_GAP}")
        return

    # Filter 2: 60% Body Ratio
    candle_range = high_p - low_p
    if candle_range == 0:
        print(f"[{candle_time}] Skipped: Zero candle range")
        return

    body_ratio = abs(close_p - open_p) / candle_range
    if body_ratio < MIN_BODY_RATIO:
        print(f"[{candle_time}] Skipped: Body ratio {body_ratio:.2f} < {MIN_BODY_RATIO}")
        return

    swing_high = float(prev_3["High"].max())
    swing_low = float(prev_3["Low"].min())
    atm_strike = round(close_p / 50) * 50

    signal = None
    if (close_p > open_p and close_p > swing_high and ema20 > ema50 and 
        st_dir == 1 and trend_15m == 1 and 50 <= rsi <= 75):
        signal = "BUY CE (CALL)"
        strike_text = f"{atm_strike} CE"
    elif (close_p < open_p and close_p < swing_low and ema20 < ema50 and 
          st_dir == -1 and trend_15m == -1 and 25 <= rsi <= 45):
        signal = "BUY PE (PUT)"
        strike_text = f"{atm_strike} PE"

    if signal:
        msg = (
            f"🚨 *NIFTY 5-MIN PRO ALERT* 🚨\n\n"
            f"📌 *Signal:* {signal}\n"
            f"🎯 *Strike:* `{strike_text}` (1 Lot = {LOT_SIZE} Qty)\n"
            f"⏰ *Candle Time:* {candle_time} IST\n"
            f"📊 *Nifty Spot:* {close_p:.2f}\n\n"
            f"📈 *Confirmed Filters:*\n"
            f"• 5m & 15m Trend: Aligned ✅\n"
            f"• Supertrend (10,3): Aligned ✅\n"
            f"• EMA Gap: {ema_gap:.1f} pts\n"
            f"• Body Ratio: {body_ratio*100:.0f}%\n"
            f"• RSI (14): {rsi:.1f}\n\n"
            f"🛡 *Risk Management:*\n"
            f"• *Stoploss:* {OPTION_SL} pts (Option)\n"
            f"• *Target:* {OPTION_TARGET} pts (Option)\n"
            f"• *Time Exit:* 30 mins (6 candles)"
        )
        send_telegram(msg)
        print(f"Alert sent: {signal} at {candle_time}")
    else:
        print(f"[{candle_time}] No breakout signal.")

if __name__ == "__main__":
    run_bot()
