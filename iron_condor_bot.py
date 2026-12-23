import os
import math
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime
import pytz

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

def send_telegram(message):
    url = "https://" + "api." + "telegram.org/bot" + str(TELEGRAM_TOKEN) + "/sendMessage"
    r = requests.post(url, json={"chat_id": CHAT_ID, "text": message, "parse_mode": "Markdown"})
    r.raise_for_status()

def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def bs_price(S, K, T, r, sigma, opt_type):
    if T <= 0.0001:
        return max(0.0, S - K) if opt_type == "CE" else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if opt_type == "CE":
        return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    else:
        return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)

def run_bot():
    vix_df = yf.download("^INDIAVIX", period="5d", interval="1d", progress=False)
    vix = round(float(vix_df["Close"].squeeze().iloc[-1]), 2)
    
    nifty_df = yf.download("^NSEI", period="5d", interval="15m", progress=False)
    spot = round(float(nifty_df["Close"].squeeze().iloc[-1]), 2)
    
    sigma = max(vix / 100.0, 0.10)
    r = 0.07
    T_start = 6.25 / 365.0
    
    atm = round(spot / 50) * 50
    ce_strikes = [atm + i * 50 for i in range(1, 45)]
    pe_strikes = [atm - i * 50 for i in range(1, 45)]
    
    def pick(strikes, target, otype):
        best_k, best_p, min_d = strikes[0], 0.0, 1e9
        for k in strikes:
            p = bs_price(spot, k, T_start, r, sigma, otype)
            if abs(p - target) < min_d:
                min_d, best_k, best_p = abs(p - target), k, round(p, 1)
        return best_k, best_p

    s_ce_k, s_ce_p = pick(ce_strikes, 52.0, "CE")
    b_ce_k, b_ce_p = pick(ce_strikes, 11.0, "CE")
    s_pe_k, s_pe_p = pick(pe_strikes, 52.0, "PE")
    b_pe_k, b_pe_p = pick(pe_strikes, 11.0, "PE")
    
    net_credit = round((s_ce_p + s_pe_p) - (b_ce_p + b_pe_p), 2)
    target_pts = round(net_credit * 0.60, 1)
    est_target_inr = round(target_pts * 65, 0)
    est_sl_inr = round(net_credit * 65, 0)
    
    status = "✅ सुरक्षित (VIX < 18 - ट्रेड लें)" if vix < 18.0 else "⚠️ सावधान (VIX >= 18 - इस हफ्ते स्किप करें)"
    
    msg = (
        f"🦅 *WEEKLY POSITIONAL IRON CONDOR*\n"
        f"📅 *Hold:* Friday 9:30 AM ➡️ Wednesday 3:00 PM\n"
        f"📍 *Spot:* `{spot}` | *India VIX:* `{vix}`\n"
        f"📌 *स्थिति:* {status}\n\n"
        f"1️⃣ *पहले BUY करें (Hedge):*\n"
        f"• `{b_ce_k} CE` (~₹{b_ce_p})\n"
        f"• `{b_pe_k} PE` (~₹{b_pe_p})\n\n"
        f"2️⃣ *फिर SELL करें (Main Legs):*\n"
        f"• `{s_ce_k} CE` (~₹{s_ce_p})\n"
        f"• `{s_pe_k} PE` (~₹{s_pe_p})\n\n"
        f"💰 *Net Credit:* ₹{net_credit}/शेर\n"
        f"🎯 *Profit Target (60%):* `+₹{est_target_inr}/लॉट` मिलते ही एग्ज़िट\n"
        f"🛑 *Combined Max SL (100%):* `-₹{est_sl_inr}/लॉट` पर एग्ज़िट"
    )
    send_telegram(msg)

if __name__ == "__main__":
    run_bot()
