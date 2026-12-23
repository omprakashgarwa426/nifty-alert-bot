import os
import math
import requests
import yfinance as yf
import pandas as pd
import numpy as np

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

def send_telegram(message):
    host = "api.telegram.org"
    url = f"https://{host}/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": CHAT_ID, "text": message, "parse_mode": "Markdown"})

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

def run_backtest():
    nifty = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    vix_df = yf.download("^INDIAVIX", period="65d", interval="1d", progress=False)
    
    nifty.index = nifty.index.tz_convert("Asia/Kolkata")
    vix_series = vix_df["Close"].squeeze()
    vix_series.index = pd.to_datetime(vix_series.index).date
    
    df_15m = nifty.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    high, low, close = df_15m["High"].squeeze(), df_15m["Low"].squeeze(), df_15m["Close"].squeeze()
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    plus_dm = (high - high.shift()).where(((high - high.shift()) > (low.shift() - low)) & ((high - high.shift()) > 0), 0.0)
    minus_dm = (low.shift() - low).where(((low.shift() - low) > (high - high.shift())) & ((low.shift() - low) > 0), 0.0)
    dx = 100 * ((100 * plus_dm.rolling(14).mean() / atr - 100 * minus_dm.rolling(14).mean() / atr).abs() /
                (100 * plus_dm.rolling(14).mean() / atr + 100 * minus_dm.rolling(14).mean() / atr))
    df_15m["ADX"] = dx.rolling(14).mean()
    
    nifty_close = nifty["Close"].squeeze()
    nifty_high = nifty["High"].squeeze()
    nifty_low = nifty["Low"].squeeze()
    
    dates = sorted(list(set(nifty.index.date)))
    results = []
    r = 0.07
    lot_size = 65
    brokerage_per_day = 160.0
    
    for d in dates:
        day_mask = (nifty.index.date == d)
        day_close = nifty_close[day_mask]
        day_high = nifty_high[day_mask]
        day_low = nifty_low[day_mask]
        if len(day_close) < 20:
            continue
            
        weekday = d.weekday()
        is_expiry = (weekday == 3)
        days_to_exp = (3 - weekday) % 7
        
        entry_str = "09:45" if is_expiry else "09:30"
        exit_str = "15:00" if is_expiry else "15:15"
        
        entry_bars = [t for t in day_close.index if t.strftime("%H:%M") >= entry_str]
        if not entry_bars:
            continue
        entry_time = entry_bars[0]
        
        prev_vix_dates = [vd for vd in vix_series.index if vd <= d]
        vix = float(vix_series[prev_vix_dates[-1]]) if prev_vix_dates else 14.0
        
        adx_bars = df_15m[df_15m.index <= entry_time]["ADX"].dropna()
        adx = float(adx_bars.iloc[-1]) if len(adx_bars) > 0 else 18.0
        
        if vix >= 16.0 or adx >= 22.0:
            continue
            
        spot_entry = float(day_close[entry_time])
        sigma = max(vix / 100.0, 0.10)
        T_start = max(days_to_exp + 0.25, 0.25) / 365.0
        
        sell_target = 18.0 if is_expiry else 32.0
        buy_target = 3.0 if is_expiry else 6.0
        sl_pct = 0.75 if is_expiry else 0.45
        
        atm = round(spot_entry / 50) * 50
        ce_strikes = [atm + i * 50 for i in range(1, 35)]
        pe_strikes = [atm - i * 50 for i in range(1, 35)]
        
        def pick(strikes, target, otype):
            best_k, best_p, min_d = strikes[0], 0.0, 1e9
            for k in strikes:
                p = bs_price(spot_entry, k, T_start, r, sigma, otype)
                if abs(p - target) < min_d:
                    min_d, best_k, best_p = abs(p - target), k, p
            return best_k, best_p

        s_ce_k, s_ce_in = pick(ce_strikes, sell_target, "CE")
        b_ce_k, b_ce_in = pick(ce_strikes, buy_target, "CE")
        s_pe_k, s_pe_in = pick(pe_strikes, sell_target, "PE")
        b_pe_k, b_pe_in = pick(pe_strikes, buy_target, "PE")
        
        ce_sl = s_ce_in * (1 + sl_pct)
        pe_sl = s_pe_in * (1 + sl_pct)
        
        ce_active, pe_active = True, True
        s_ce_out, s_pe_out = s_ce_in, s_pe_in
        
        trade_bars = [t for t in day_close.index if entry_time < t <= day_close.index[-1] and t.strftime("%H:%M") <= exit_str]
        total_bars = max(len(trade_bars), 1)
        
        for idx, t in enumerate(trade_bars):
            frac = (idx + 1) / total_bars
            T_now = max(T_start - (0.25 / 365.0) * frac, 0.0001)
            
            s_high = float(day_high[t])
            s_low = float(day_low[t])
            s_c = float(day_close[t])
            
            if ce_active:
                p_ce_worst = bs_price(s_high, s_ce_k, T_now, r, sigma, "CE")
                if p_ce_worst >= ce_sl:
                    s_ce_out = ce_sl
                    ce_active = False
                else:
                    s_ce_out = bs_price(s_c, s_ce_k, T_now, r, sigma, "CE")
                    
            if pe_active:
                p_pe_worst = bs_price(s_low, s_pe_k, T_now, r, sigma, "PE")
                if p_pe_worst >= pe_sl:
                    s_pe_out = pe_sl
                    pe_active = False
                else:
                    s_pe_out = bs_price(s_c, s_pe_k, T_now, r, sigma, "PE")
                    
            last_c = s_c
            last_T = T_now
            
        if not trade_bars:
            continue
            
        b_ce_out = bs_price(last_c, b_ce_k, last_T, r, sigma, "CE")
        b_pe_out = bs_price(last_c, b_pe_k, last_T, r, sigma, "PE")
        
        pts_pnl = (s_ce_in - s_ce_out) + (s_pe_in - s_pe_out) + (b_ce_out - b_ce_in) + (b_pe_out - b_pe_in)
        net_inr = (pts_pnl * lot_size) - brokerage_per_day
        results.append(net_inr)

    total_trades = len(results)
    if total_trades == 0:
        send_telegram("⚠️ Backtest में कोई ट्रेड नहीं मिला।")
        return
        
    wins = sum(1 for x in results if x > 0)
    losses = total_trades - wins
    win_rate = round((wins / total_trades) * 100, 2)
    net_profit = round(sum(results), 2)
    avg_win = round(np.mean([x for x in results if x > 0]), 2) if wins > 0 else 0
    avg_loss = round(np.mean([x for x in results if x <= 0]), 2) if losses > 0 else 0
    
    cum = np.cumsum(results)
    peak = np.maximum.accumulate(cum)
    max_dd = round(float(np.min(cum - peak)), 2)

    report = (
        f"📊 *IRON CONDOR 60-DAY BACKTEST*\n"
        f"_(VIX < 16 & ADX < 22 फ़िल्टर के साथ)_\n\n"
        f"• *कुल ट्रेड दिन:* `{total_trades}`\n"
        f"• *Win / Loss:* `{wins}W` / `{losses}L`\n"
        f"• *Win Rate:* *{win_rate}%*\n"
        f"• *औसत मुनाफा (Win):* `+₹{avg_win}`\n"
        f"• *औसत नुकसान (Loss):* `₹{avg_loss}`\n"
        f"• *Max Drawdown:* `₹{max_dd}`\n"
        f"• *Net Profit (₹160/दिन ब्रोकरेज काटकर):* *₹{net_profit}*"
    )
    send_telegram(report)

if __name__ == "__main__":
    run_backtest()
