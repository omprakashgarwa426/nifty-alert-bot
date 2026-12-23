import os
import math
import datetime
import pytz
import requests
import yfinance as yf

# Telegram Credentials from GitHub Secrets
BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

IST = pytz.timezone("Asia/Kolkata")
LOT_SIZE = 65  # Nifty Lot Size

def norm_cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def send_telegram_message(message):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials missing!")
        return
    url = "https://" + "api.telegram.org/bot" + str(BOT_TOKEN) + "/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    response = requests.post(url, json=payload)
    print("Telegram Status:", response.status_code)

def black_scholes_price(S, K, T, r, sigma, option_type="CE"):
    if T <= 0:
        return max(0.0, S - K) if option_type == "CE" else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "CE":
        return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    else:
        return K * norm_cdf(-d2) * math.exp(-r * T) - S * norm_cdf(-d1)

def get_next_tuesday_expiry(now):
    # Weekday: Monday=0, Tuesday=1, Wednesday=2, Thursday=3, Friday=4
    days_ahead = 1 - now.weekday()
    if days_ahead <= 0:
        days_ahead += 7
    expiry_date = (now + datetime.timedelta(days=days_ahead)).date()
    expiry_dt = IST.localize(datetime.datetime.combine(expiry_date, datetime.time(15, 30)))
    return expiry_dt

def run_bot():
    now = datetime.datetime.now(IST)
    print(f"Running Weekly Positional Iron Condor Bot at {now.strftime('%Y-%m-%d %H:%M:%S')} IST")

    # Fetch Nifty 50 Spot and India VIX
    nifty = yf.Ticker("^NSEI")
    vix = yf.Ticker("^INDIAVIX")

    nifty_hist = nifty.history(period="5d", interval="5m")
    vix_hist = vix.history(period="5d", interval="1d")

    if nifty_hist.empty or vix_hist.empty:
        send_telegram_message("⚠️ *WEEKLY IRON CONDOR ALERT*\nमार्केट डेटा नहीं मिल पाया। कृपया बाद में जांचें।")
        return

    spot = round(float(nifty_hist["Close"].iloc[-1]), 2)
    current_vix = round(float(vix_hist["Close"].iloc[-1]), 2)

    # Check VIX Filter (Target VIX < 18)
    if current_vix >= 18.0:
        msg = (
            f"🦅 *WEEKLY IRON CONDOR (Wed -> Mon)*\n"
            f"📅 तारीख: {now.strftime('%d %b %Y')}\n"
            f"📊 Nifty Spot: *{spot}* | India VIX: *{current_vix}*\n\n"
            f"⛔ *स्थिति: NO TRADE (असुरक्षित)*\n"
            f"कारण: India VIX 18 से ऊपर है ({current_vix})। इस हफ्ते ट्रेड न लें।"
        )
        send_telegram_message(msg)
        return

    # Calculate Expiry (Next Tuesday 3:30 PM)
    expiry_dt = get_next_tuesday_expiry(now)
    dte_days = (expiry_dt - now).total_seconds() / (365.0 * 24 * 3600)
    sigma = current_vix / 100.0
    r = 0.07

    # Strike Selection (~1.4% OTM for Sell, +350 pts Hedge)
    atm = round(spot / 50) * 50
    sell_dist = round((spot * 0.014) / 50) * 50
    hedge_width = 350

    sell_ce = atm + sell_dist
    sell_pe = atm - sell_dist
    buy_ce = sell_ce + hedge_width
    buy_pe = sell_pe - hedge_width

    # Estimate Option Premiums
    p_sell_ce = round(black_scholes_price(spot, sell_ce, dte_days, r, sigma, "CE"), 1)
    p_sell_pe = round(black_scholes_price(spot, sell_pe, dte_days, r, sigma, "PE"), 1)
    p_buy_ce = round(black_scholes_price(spot, buy_ce, dte_days, r, sigma, "CE"), 1)
    p_buy_pe = round(black_scholes_price(spot, buy_pe, dte_days, r, sigma, "PE"), 1)

    net_credit = round((p_sell_ce + p_sell_pe) - (p_buy_ce + p_buy_pe), 1)
    total_credit_lot = round(net_credit * LOT_SIZE, 1)
    target_profit_lot = round(total_credit_lot * 0.60, 1)
    max_sl_lot = round(total_credit_lot * 1.00, 1)

    msg = (
        f"🦅 *WEEKLY POSITIONAL IRON CONDOR*\n"
        f"🗓️ *Expiry: {expiry_dt.strftime('%d %b %Y')} (Tuesday)*\n"
        f"📊 Nifty Spot: *{spot}* | VIX: *{current_vix}*\n"
        f"✅ *स्थिति: सुरक्षित (VIX < 18)*\n\n"
        f"1️⃣ *पहले BUY करें (Hedge - 1 Lot = {LOT_SIZE}):*\n"
        f"• *{buy_ce} CE* (~₹{p_buy_ce})\n"
        f"• *{buy_pe} PE* (~₹{p_buy_pe})\n\n"
        f"2️⃣ *फिर SELL करें (Main Legs - 1 Lot = {LOT_SIZE}):*\n"
        f"• *{sell_ce} CE* (~₹{p_sell_ce})\n"
        f"• *{sell_pe} PE* (~₹{p_sell_pe})\n\n"
        f"💰 *अनुमानित Net Credit:* ₹{net_credit}/शेयर (~₹{total_credit_lot}/लॉट)\n"
        f"🎯 *Profit Target (60%):* ~₹{target_profit_lot} मुनाफा दिखने पर निकलें\n"
        f"🛑 *Combined SL (100%):* कुल नुकसान ~₹{max_sl_lot} होने पर निकलें\n"
        f"⏰ *Time Exit:* सोमवार (Monday) 03:00 PM\n\n"
        f"💡 _नोट: ट्रेड ऐप में चल रहे लाइव भाव पर लें और उसी के अनुसार 60% टारगेट व 100% SL सेट करें।_"
    )
    send_telegram_message(msg)

if __name__ == "__main__":
    run_bot()
