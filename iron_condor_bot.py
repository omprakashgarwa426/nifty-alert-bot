import os
import time
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime
import pytz

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

def send_telegram(message):
    base = "https://telegram.org"
    url = base + str(TELEGRAM_TOKEN) + "/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    r = requests.post(url, json=payload)
    r.raise_for_status()

def get_market_filters():
    try:
        vix_df = yf.download("^INDIAVIX", period="5d", interval="1d", progress=False)
        vix = round(float(vix_df["Close"].squeeze().iloc[-1]), 2)
        
        nifty_df = yf.download("^NSEI", period="5d", interval="15m", progress=False)
        high = nifty_df["High"].squeeze()
        low = nifty_df["Low"].squeeze()
        close = nifty_df["Close"].squeeze()
        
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
        
        return vix, adx
    except Exception:
        return None, None

def fetch_nse_option_chain():
    home_url = "https://nseindia.com"
    api_url = home_url + "/api/option-chain-indices?symbol=NIFTY"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": home_url + "/option-chain"
    }
    session = requests.Session()
    for _ in range(4):
        try:
            session.get(home_url, headers=headers, timeout=10)
            time.sleep(2)
            resp = session.get(api_url, headers=headers, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                if "records" in data:
                    return data
        except Exception:
            time.sleep(2)
    return None

def find_closest_strike(options, target_price, opt_type):
    best_strike = None
    best_ltp = 0
    min_diff = float("inf")
    for item in options:
        if opt_type in item:
            ltp = item[opt_type].get("lastPrice", 0)
            if ltp > 0:
                diff = abs(ltp - target_price)
                if diff < min_diff:
                    min_diff = diff
                    best_strike = item["strikePrice"]
                    best_ltp = ltp
    return best_strike, best_ltp

def run_bot():
    ist = pytz.timezone("Asia/Kolkata")
    now = datetime.now(ist)
    
    data = fetch_nse_option_chain()
    if not data:
        send_telegram("⚠️ *Iron Condor Alert:* NSE से Option Chain डेटा नहीं मिल पाया (GitHub सर्वर ब्लॉक के कारण)। 2 मिनट बाद दोबारा चलाएं।")
        return

    records = data["records"]
    spot_price = records["underlyingValue"]
    current_expiry = records["expiryDates"][0]
    
    today_str = now.strftime("%d-%b-%Y")
    is_expiry = (today_str == current_expiry)
    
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

    expiry_options = [d for d in records["data"] if d["expiryDate"] == current_expiry]
    
    sell_ce_strike, sell_ce_ltp = find_closest_strike(expiry_options, sell_target, "CE")
    buy_ce_strike, buy_ce_ltp = find_closest_strike(expiry_options, buy_target, "CE")
    sell_pe_strike, sell_pe_ltp = find_closest_strike(expiry_options, sell_target, "PE")
    buy_pe_strike, buy_pe_ltp = find_closest_strike(expiry_options, buy_target, "PE")
    
    sell_ce_sl = round(sell_ce_ltp * (1 + sl_pct), 1)
    sell_pe_sl = round(sell_pe_ltp * (1 + sl_pct), 1)
    
    net_credit = round((sell_ce_ltp + sell_pe_ltp) - (buy_ce_ltp + buy_pe_ltp), 2)
    est_profit_lot = round(net_credit * 65, 0)
    
    vix, adx = get_market_filters()
    filter_msg = ""
    if vix is not None and adx is not None:
        status = "✅ सुरक्षित (Sideways अनुकूल)" if (vix < 16 and adx < 22) else "⚠️ सावधान (उच्च अस्थिरता/ट्रेंड)"
        filter_msg = f"\n📊 *मार्केट फ़िल्टर:* VIX: `{vix}` | ADX: `{adx}`\n📌 *स्थिति:* {status}\n"

    msg = (
        f"🦅 *NIFTY INTRADAY IRON CONDOR*\n"
        f"{day_label} | Expiry: `{current_expiry}`\n"
        f"📍 *Spot Price:* `{spot_price}`\n"
        f"{filter_msg}\n"
        f"1️⃣ *पहले BUY करें (Hedge):*\n"
        f"• `{buy_ce_strike} CE` @ ₹{buy_ce_ltp}\n"
        f"• `{buy_pe_strike} PE` @ ₹{buy_pe_ltp}\n\n"
        f"2️⃣ *फिर SELL करें (Main Legs):*\n"
        f"• `{sell_ce_strike} CE` @ ₹{sell_ce_ltp} | 🛑 SL: *₹{sell_ce_sl}*\n"
        f"• `{sell_pe_strike} PE` @ ₹{sell_pe_ltp} | 🛑 SL: *₹{sell_pe_sl}*\n\n"
        f"💰 *Net Credit:* ₹{net_credit}/शेर (~₹{est_profit_lot} मैक्स/लॉट)\n"
        f"⏰ *Time Exit:* `{exit_time}`"
    )
    send_telegram(msg)

if __name__ == "__main__":
    run_bot()
