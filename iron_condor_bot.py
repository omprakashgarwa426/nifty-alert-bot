import os
import math
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import pytz

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

def send_telegram(message):
    host = "api.telegram.org"
    url = f"https://{host}/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    r = requests.post(url, json=payload)
    r.raise_for_status()

def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def bs_price(S, K, T, r, sigma, opt_type):
    if T <= 0:
        return max(0.0, S - K) if opt_type == "CE" else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if opt_type == "CE":
        return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    else:
        return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)

def get_market_data():
    vix_df = yf.download("^INDIAVIX", period="5d", interval="1d", progress=False)
    vix = round(float(vix_df["Close"].squeeze().iloc[-1]), 2)
    
    nifty_df = yf.download("^NSEI", period="5d", interval="15m", progress=False)
    high = nifty_df["High"].squeeze()
    low = nifty_df["Low"].squeeze()
    close = nifty_df["Close"].squeeze()
    spot = round(float(close.iloc[-1]), 2)
    
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    
    up_move = high - high.shift()
    down_move = low.shift() - low
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr)
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di))
    adx = round(float(dx.rolling(14).mean().iloc[-1]), 2)
    
    return spot, vix, adx

def run_bot():
    ist = pytz.timezone("Asia/Kolkata")
    now = datetime.now(ist)
    weekday = now.weekday()  # Mon=0, Tue=1, Wed=2, Thu=3, Fri=4
    
    # Nifty Weekly Expiry (Thursday = 3)
    days_to_exp = (3 - weekday) % 7
    is_expiry = (days_to_exp == 0)
    
    # Remaining trading days fraction (minimum 0.25 day on expiry morning)
    T = max(days_to_exp + 0.25, 0.25) / 365.0
    
    spot, vix, adx = get_market_data()
    sigma = max(vix / 100.0, 0.10)
    r = 0.07
    
    if is_expiry:
        sell_target = 18.0
        buy_target = 3.0
        sl_pct = 0.75
        day_label = "🔥 EXPIRY DAY"
        exit_time = "03:00 PM"
    else:
        sell_target = 32.0
        buy_target = 6.0
        sl_pct = 0.45
        day_label = "📅 NORMAL DAY"
        exit_time = "03:15 PM"

    atm = round(spot / 50) * 50
    ce_strikes = [atm + i * 50 for i in range(1, 35)]
    pe_strikes = [atm - i * 50 for i in range(1, 35)]
    
    def pick_strike(strikes, target, opt_type):
        best_k = strikes[0]
        best_p = 0.0
        min_diff = float("inf")
        for k in strikes:
            p = bs_price(spot, k, T, r, sigma, opt_type)
            diff = abs(p - target)
            if diff < min_diff:
                min_diff = diff
                best_k = k
                best_p = round(p, 1)
        return best_k, best_p

    sell_ce_k, sell_ce_p = pick_strike(ce_strikes, sell_target, "CE")
    buy_ce_k, buy_ce_p = pick_strike(ce_strikes, buy_target, "CE")
    sell_pe_k, sell_pe_p = pick_strike(pe_strikes, sell_target, "PE")
    buy_pe_k, buy_pe_p = pick_strike(pe_strikes, buy_target, "PE")
    
    sell_ce_sl = round(sell_ce_p * (1 + sl_pct), 1)
    sell_pe_sl = round(sell_pe_p * (1 + sl_pct), 1)
    
    net_credit = round((sell_ce_p + sell_pe_p) - (buy_ce_p + buy_pe_p), 2)
    est_profit = round(net_credit * 65, 0)
    
    status = "✅ सुरक्षित (Sideways अनुकूल)" if (vix < 16 and adx < 22) else "⚠️ सावधान (उच्च अस्थिरता/ट्रेंड)"
    
    msg = (
        f"🦅 *NIFTY INTRADAY IRON CONDOR*\n"
        f"{day_label} | Spot: `{spot}`\n"
        f"📊 *फ़िल्टर:* VIX `{vix}` | ADX `{adx}`\n"
        f"📌 *स्थिति:* {status}\n\n"
        f"1️⃣ *पहले BUY करें (Hedge):*\n"
        f"• `{buy_ce_k} CE` (~₹{buy_ce_p})\n"
        f"• `{buy_pe_k} PE` (~₹{buy_pe_p})\n\n"
        f"2️⃣ *फिर SELL करें (Main Legs):*\n"
        f"• `{sell_ce_k} CE` (~₹{sell_ce_p}) | 🛑 SL: *+45% (₹{sell_ce_sl})*\n"
        f"• `{sell_pe_k} PE` (~₹{sell_pe_p}) | 🛑 SL: *+45% (₹{sell_pe_sl})*\n\n"
        f"💰 *अनुमानित Net Credit:* ₹{net_credit}/शेर (~₹{est_profit}/लॉट)\n"
        f"⏰ *Time Exit:* `{exit_time}`"
    )
    send_telegram(msg)

if __name__ == "__main__":
    run_bot()
