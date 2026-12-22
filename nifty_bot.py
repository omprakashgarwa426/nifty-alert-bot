import os
import datetime
import requests
import yfinance as yf
import pandas as pd

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

SYMBOL = "^NSEI"
OPTION_SL = 15
OPTION_TARGET = 30

def send_telegram_alert(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing!")
        return
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"

    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    try:
        requests.post(url, json=payload, timeout=10)
    except Exception as e:
        print(f"Telegram Error: {e}")

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def get_atm_strike(spot_price):
    return round(spot_price / 50) * 50

def check_market_setup():
    utc_now = datetime.datetime.now(datetime.timezone.utc)
    ist_now = utc_now + datetime.timedelta(hours=5, minutes=30)
    
    if ist_now.weekday() >= 5:
        print("Weekend - Market Closed")
        return

    start_time = ist_now.replace(hour=9, minute=30, second=0, microsecond=0)
    end_time = ist_now.replace(hour=14, minute=45, second=0, microsecond=0)
    
    if not (start_time <= ist_now <= end_time):
        print(f"Outside trading hours: {ist_now.strftime('%H:%M')} IST")
        return

    try:
        df = yf.download(SYMBOL, period="5d", interval="5m", progress=False)
        if df.empty or len(df) < 60:
            print("Not enough data")
            return

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
        df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['RSI'] = calculate_rsi(df['Close'], 14)

        curr = df.iloc[-2]
        prev_3 = df.iloc[-5:-2]

        open_p = float(curr['Open'])
        high_p = float(curr['High'])
        low_p = float(curr['Low'])
        close_p = float(curr['Close'])
        ema20 = float(curr['EMA20'])
        ema50 = float(curr['EMA50'])
        rsi = float(curr['RSI'])

        candle_range = high_p - low_p
        if candle_range == 0:
            return
        body_ratio = abs(close_p - open_p) / candle_range

        swing_high = float(prev_3['High'].max())
        swing_low = float(prev_3['Low'].min())
        atm_strike = get_atm_strike(close_p)

        # BULLISH SETUP (BUY CE)
        if (
            close_p > open_p and
            body_ratio >= 0.60 and
            close_p > swing_high and
            close_p > ema20 and ema20 > ema50 and
            55 <= rsi <= 70
        ):
            msg = (
                f"🟢 *NIFTY BUY CE ALERT*\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"📍 *Spot Price:* {close_p:.2f}\n"
                f"🎯 *Suggested Strike:* {atm_strike} CE\n"
                f"🛑 *Option SL:* {OPTION_SL} pts\n"
                f"💰 *Option Target:* {OPTION_TARGET} pts (1:2)\n"
                f"⏳ *Time Exit:* 15 mins (3 candles)\n"
                f"📊 *Logic:* Swing High Breakout + EMA20>50 + RSI ({rsi:.1f})"
            )
            send_telegram_alert(msg)
            print("Bullish Alert Sent!")

        # BEARISH SETUP (BUY PE)
        elif (
            close_p < open_p and
            body_ratio >= 0.60 and
            close_p < swing_low and
            close_p < ema20 and ema20 < ema50 and
            30 <= rsi <= 45
        ):
            msg = (
                f"🔴 *NIFTY BUY PE ALERT*\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"📍 *Spot Price:* {close_p:.2f}\n"
                f"🎯 *Suggested Strike:* {atm_strike} PE\n"
                f"🛑 *Option SL:* {OPTION_SL} pts\n"
                f"💰 *Option Target:* {OPTION_TARGET} pts (1:2)\n"
                f"⏳ *Time Exit:* 15 mins (3 candles)\n"
                f"📊 *Logic:* Swing Low Breakdown + EMA20<50 + RSI ({rsi:.1f})"
            )
            send_telegram_alert(msg)
            print("Bearish Alert Sent!")
        else:
            print(f"No setup at {ist_now.strftime('%H:%M')} IST. Spot: {close_p:.2f}, RSI: {rsi:.1f}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_market_setup()
