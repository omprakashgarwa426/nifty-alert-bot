import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

def send_telegram(msg):
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        base_url = "https://" + "api.telegram.org" + "/bot"
        url = f"{base_url}{TELEGRAM_BOT_TOKEN}/sendMessage"
        requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"}, timeout=15)

# 2 सितंबर 2025 से मंगलवार एक्सपायरी शुरू हुई थी
START_DATE = "2025-09-02"
END_DATE = datetime.now().strftime("%Y-%m-%d")

nifty = yf.download("^NSEI", start=START_DATE, end=END_DATE, interval="1h", progress=False)
vix = yf.download("^INDIAVIX", start=START_DATE, end=END_DATE, interval="1d", progress=False)

if isinstance(nifty.columns, pd.MultiIndex):
    nifty.columns = nifty.columns.get_level_values(0)
if isinstance(vix.columns, pd.MultiIndex):
    vix.columns = vix.columns.get_level_values(0)

if nifty.index.tz is None:
    nifty.index = nifty.index.tz_localize("Asia/Kolkata")
else:
    nifty.index = nifty.index.tz_convert("Asia/Kolkata")

vix.index = pd.to_datetime(vix.index).date

LOT_SIZE = 65
BROKERAGE_PER_WEEK = 200  # 4 legs entry + 4 legs exit (~₹200)
TARGET_PCT = 0.60
SL_PCT = 1.00

results = []
dates = sorted(list(set(nifty.index.date)))

for i, d in enumerate(dates):
    # बुधवार (Wednesday = 2) को सुबह 9:30 AM एंट्री
    if d.weekday() == 2:
        entry_day_data = nifty[nifty.index.date == d]
        if entry_day_data.empty:
            continue
        
        # VIX चेक (< 18)
        if d in vix.index:
            day_vix = float(np.squeeze(vix.loc[d]["Close"]))
        else:
            day_vix = 15.0

        if day_vix >= 18.0:
            continue

        spot_entry = float(entry_day_data.iloc[0]["Open"])
        
        # अगले सोमवार (Monday = 0, यानी 5 दिन बाद) तक के कैंडल्स निकालें
        exit_target_date = d + timedelta(days=5)
        hold_data = nifty[(nifty.index.date >= d) & (nifty.index.date <= exit_target_date)]
        
        if len(hold_data) < 5:
            continue

        # ATM से ~350 पॉइंट दूर शॉर्ट स्ट्राइक और ~350 पॉइंट आगे हेज
        short_dist = 350
        hedge_dist = 350
        
        # VIX के आधार पर प्रीमियम अनुमान
        iv = day_vix / 100.0
        t_entry = 6.0 / 365.0
        est_credit = round(spot_entry * iv * np.sqrt(t_entry) * 0.42, 2)
        est_credit = max(est_credit, 55.0)
        
        max_profit = est_credit * LOT_SIZE
        max_sl = max_profit * SL_PCT
        
        trade_pnl = 0
        status = "HOLD_EXIT"
        
        for idx, row in hold_data.iterrows():
            high_move = abs(float(row["High"]) - spot_entry)
            low_move = abs(float(row["Low"]) - spot_entry)
            max_move = max(high_move, low_move)
            
            # यदि स्पॉट शॉर्ट स्ट्राइक को पार कर हेज के करीब जाए तो SL हिट
            if max_move >= (short_dist + 180):
                trade_pnl = -max_sl
                status = "SL_HIT"
                break
        
        if status == "HOLD_EXIT":
            spot_exit = float(hold_data.iloc[-1]["Close"])
            final_move = abs(spot_exit - spot_entry)
            
            if final_move <= short_dist:
                # सोमवार 3:00 PM तक ~68% प्रीमियम गल जाता है (60% टारगेट कैप)
                captured = min(est_credit * 0.68, est_credit * TARGET_PCT)
                trade_pnl = captured * LOT_SIZE
                status = "TARGET/EXIT"
            elif final_move <= (short_dist + hedge_dist):
                loss_pts = (final_move - short_dist) - est_credit
                trade_pnl = -max(loss_pts, 0) * LOT_SIZE
                status = "PARTIAL_LOSS"
            else:
                trade_pnl = -max_sl
                status = "MAX_LOSS"

        net_pnl = trade_pnl - BROKERAGE_PER_WEEK
        results.append(net_pnl)

total_trades = len(results)
wins = len([r for r in results if r > 0])
losses = len([r for r in results if r <= 0])
win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
avg_win = np.mean([r for r in results if r > 0]) if wins > 0 else 0
avg_loss = np.mean([r for r in results if r <= 0]) if losses > 0 else 0
net_total = sum(results)

cum_pnl = np.cumsum(results) if len(results) > 0 else np.array([0])
peak = np.maximum.accumulate(cum_pnl)
drawdown = min(cum_pnl - peak) if len(cum_pnl) > 0 else 0

report = (
    f"🦅 *TUESDAY EXPIRY IRON CONDOR BACKTEST*\n"
    f"_(Wed 9:30 AM -> Mon 3:00 PM | Since 2 Sep 2025)_\n\n"
    f"• कुल हफ्ते (Trades): {total_trades}\n"
    f"• Win / Loss: {wins}W / {losses}L\n"
    f"• Win Rate: *{win_rate:.2f}%*\n"
    f"• औसत मुनाफा (Win): +₹{avg_win:.2f}\n"
    f"• औसत नुकसान (Loss): ₹{avg_loss:.2f}\n"
    f"• Max Drawdown: ₹{drawdown:.2f}\n"
    f"• *Net Profit (ब्रोकरेज काटकर): ₹{net_total:.2f}*"
)

print(report)
send_telegram(report)
