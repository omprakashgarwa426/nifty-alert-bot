import os
import math
import requests
import yfinance as yf
import pandas as pd
import numpy as np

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

def clean_df(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def run_positional_backtest():
    nifty = clean_df(yf.download("^NSEI", period="1y", interval="1h", progress=False))
    vix_df = clean_df(yf.download("^INDIAVIX", period="1y", interval="1d", progress=False))
    
    if nifty.index.tz is None:
        nifty.index = nifty.index.tz_localize("UTC")
    nifty.index = nifty.index.tz_convert("Asia/Kolkata")
    
    vix_series = vix_df["Close"].squeeze()
    vix_series.index = pd.to_datetime(vix_series.index).date
    
    dates = sorted(list(set(nifty.index.date)))
    fridays = [d for d in dates if d.weekday() == 4]
    
    results = []
    r = 0.07
    lot_size = 65
    brokerage_per_week = 160.0
    
    for fri in fridays:
        fri_df = nifty[nifty.index.date == fri]
        if len(fri_df) == 0:
            continue
        entry_time = fri_df.index[0]
        spot_entry = float(fri_df.iloc[0]["Close"])
        
        prev_vix = [vd for vd in vix_series.index if vd <= fri]
        vix = float(vix_series[prev_vix[-1]]) if prev_vix else 14.0
        
        if vix >= 18.0:
            continue
            
        sigma = max(vix / 100.0, 0.10)
        # Friday morning to next Thursday expiry = 6.25 calendar days
        T_start = 6.25 / 365.0
        
        atm = round(spot_entry / 50) * 50
        ce_strikes = [atm + i * 50 for i in range(1, 45)]
        pe_strikes = [atm - i * 50 for i in range(1, 45)]
        
        def pick(strikes, target, otype):
            best_k, best_p, min_d = strikes[0], 0.0, 1e9
            for k in strikes:
                p = bs_price(spot_entry, k, T_start, r, sigma, otype)
                if abs(p - target) < min_d:
                    min_d, best_k, best_p = abs(p - target), k, p
            return best_k, best_p

        s_ce_k, s_ce_in = pick(ce_strikes, 52.0, "CE")
        b_ce_k, b_ce_in = pick(ce_strikes, 11.0, "CE")
        s_pe_k, s_pe_in = pick(pe_strikes, 52.0, "PE")
        b_pe_k, b_pe_in = pick(pe_strikes, 11.0, "PE")
        
        net_credit_in = (s_ce_in + s_pe_in) - (b_ce_in + b_pe_in)
        target_pts = net_credit_in * 0.60
        sl_pts = -net_credit_in * 1.00
        
        # Hold until next Wednesday (fri + 5 days) 15:00
        end_date = fri + pd.Timedelta(days=5)
        hold_df = nifty[(nifty.index > entry_time) & (nifty.index.date <= end_date)]
        if len(hold_df) == 0:
            continue
            
        final_pts = 0.0
        for t, row in hold_df.iterrows():
            days_passed = (t - entry_time).total_seconds() / 86400.0
            T_now = max(T_start - (days_passed / 365.0), 0.5 / 365.0)
            
            s_c = float(row["Close"])
            s_ce_curr = bs_price(s_c, s_ce_k, T_now, r, sigma, "CE")
            s_pe_curr = bs_price(s_c, s_pe_k, T_now, r, sigma, "PE")
            b_ce_curr = bs_price(s_c, b_ce_k, T_now, r, sigma, "CE")
            b_pe_curr = bs_price(s_c, b_pe_k, T_now, r, sigma, "PE")
            
            curr_pts = (s_ce_in - s_ce_curr) + (s_pe_in - s_pe_curr) + (b_ce_curr - b_ce_in) + (b_pe_curr - b_pe_in)
            final_pts = curr_pts
            
            if curr_pts >= target_pts or curr_pts <= sl_pts:
                break
                
        net_inr = (final_pts * lot_size) - brokerage_per_week
        results.append(net_inr)

    total_trades = len(results)
    if total_trades == 0:
        send_telegram("⚠️ Positional Backtest में कोई ट्रेड नहीं मिला।")
        return
        
    wins = sum(1 for x in results if x > 0)
    losses = total_trades - wins
    win_rate = round((wins / total_trades) * 100, 2)
    net_profit = round(sum(results), 2)
    avg_win = round(float(np.mean([x for x in results if x > 0])), 2) if wins > 0 else 0
    avg_loss = round(float(np.mean([x for x in results if x <= 0])), 2) if losses > 0 else 0
    
    cum = np.cumsum(results)
    peak = np.maximum.accumulate(cum)
    max_dd = round(float(np.min(cum - peak)), 2)

    report = (
        f"🦅 *POSITIONAL IRON CONDOR (1-YEAR BACKTEST)*\n"
        f"_(Fri 9:30 AM -> Wed 3:00 PM | 60% Target | 100% SL)_\n\n"
        f"• *कुल हफ्ते (Trades):* `{total_trades}`\n"
        f"• *Win / Loss:* `{wins}W` / `{losses}L`\n"
        f"• *Win Rate:* *{win_rate}%*\n"
        f"• *औसत मुनाफा (Win):* `+₹{avg_win}`\n"
        f"• *औसत नुकसान (Loss):* `₹{avg_loss}`\n"
        f"• *Max Drawdown:* `₹{max_dd}`\n"
        f"• *Net Profit (1 साल, ब्रोकरेज काटकर):* *₹{net_profit}*"
    )
    send_telegram(report)

if __name__ == "__main__":
    run_positional_backtest()
