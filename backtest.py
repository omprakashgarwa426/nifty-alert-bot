import yfinance as yf
import pandas as pd
import numpy as np

# Strategy & Risk Constants
LOT_SIZE = 65
OPTION_SL = 15
OPTION_TARGET = 50
HOLD_CANDLES = 18          # 90 mins (18 candles of 5-min)
BROKERAGE_PER_TRADE = 70   # Rs 70 per trade (Brokerage + Taxes + Slippage buffer)
MIN_BODY_RATIO = 0.60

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

print("Fetching last 60 days of 5-minute Nifty data...")
df = yf.download("^NSEI", period="60d", interval="5m", progress=False)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df.index = df.index.tz_convert("Asia/Kolkata")

# 5-Minute Indicators
df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
df['RSI'] = calculate_rsi(df['Close'], 14)
df = add_supertrend(df, period=10, multiplier=3)

# 15-Minute Resampled Data & Indicators (No Look-Ahead Bias)
df_15m = df.resample('15min', offset='15min').agg({
    'Open': 'first',
    'High': 'max',
    'Low': 'min',
    'Close': 'last'
}).dropna()

df_15m['EMA20_15M'] = df_15m['Close'].ewm(span=20, adjust=False).mean()
df_15m['EMA50_15M'] = df_15m['Close'].ewm(span=50, adjust=False).mean()
df_15m['TREND_15M'] = np.where(df_15m['EMA20_15M'] > df_15m['EMA50_15M'], 1, -1)

# Shift by 1 so each 5m bar only sees the LAST COMPLETED 15m candle
df_15m['TREND_15M_COMPLETED'] = df_15m['TREND_15M'].shift(1)
df = pd.merge_asof(df, df_15m[['TREND_15M_COMPLETED']], left_index=True, right_index=True, direction="backward")

def run_backtest(min_ema_gap, use_trailing_sl=False):
    trades = []
    i = 50
    while i < len(df) - HOLD_CANDLES - 1:
        row = df.iloc[i]
        ts = df.index[i]
        
        # Trading hours filter: 9:30 AM to 2:45 PM (avoiding 11:00 AM - 1:00 PM chop)
        if not ((ts.hour == 9 and ts.minute >= 30) or (ts.hour == 10) or (ts.hour == 13) or (ts.hour == 14 and ts.minute <= 45)):
            i += 1
            continue
            
        if pd.isna(row['TREND_15M_COMPLETED']):
            i += 1
            continue
            
        prev_3 = df.iloc[i-3:i]
        open_p, high_p, low_p, close_p = float(row['Open']), float(row['High']), float(row['Low']), float(row['Close'])
        ema20, ema50, rsi = float(row['EMA20']), float(row['EMA50']), float(row['RSI'])
        st_dir = int(row['ST_DIR'])
        trend_15m = int(row['TREND_15M_COMPLETED'])
        
        if abs(ema20 - ema50) < min_ema_gap:
            i += 1
            continue
            
        candle_range = high_p - low_p
        if candle_range == 0:
            i += 1
            continue
            
        body_ratio = abs(close_p - open_p) / candle_range
        swing_high = float(prev_3['High'].max())
        swing_low = float(prev_3['Low'].min())
        
        signal = None
        if (close_p > open_p and close_p > swing_high and ema20 > ema50 and
            st_dir == 1 and trend_15m == 1 and body_ratio >= MIN_BODY_RATIO and 50 <= rsi <= 75):
            signal = "CE"
        elif (close_p < open_p and close_p < swing_low and ema20 < ema50 and
              st_dir == -1 and trend_15m == -1 and body_ratio >= MIN_BODY_RATIO and 25 <= rsi <= 50):
            signal = "PE"
            
        if signal:
            outcome_pts = 0
            exit_step = HOLD_CANDLES
            current_sl = -OPTION_SL
            trailed = False
            
            for j in range(1, HOLD_CANDLES + 1):
                fut = df.iloc[i + j]
                if signal == "CE":
                    # Check SL first
                    if float(fut['Low']) <= close_p + (current_sl * 2):
                        outcome_pts = current_sl
                        exit_step = j
                        break
                    # Check Trailing SL trigger (+25 option pts -> lock +5 pts)
                    if use_trailing_sl and not trailed and float(fut['High']) >= close_p + (25 * 2):
                        current_sl = 5
                        trailed = True
                    # Check Target
                    if float(fut['High']) >= close_p + (OPTION_TARGET * 2):
                        outcome_pts = OPTION_TARGET
                        exit_step = j
                        break
                else:
                    # Check SL first
                    if float(fut['High']) >= close_p - (current_sl * 2):
                        outcome_pts = current_sl
                        exit_step = j
                        break
                    # Check Trailing SL trigger (+25 option pts -> lock +5 pts)
                    if use_trailing_sl and not trailed and float(fut['Low']) <= close_p - (25 * 2):
                        current_sl = 5
                        trailed = True
                    # Check Target
                    if float(fut['Low']) <= close_p - (OPTION_TARGET * 2):
                        outcome_pts = OPTION_TARGET
                        exit_step = j
                        break
            else:
                exit_close = float(df.iloc[i + HOLD_CANDLES]['Close'])
                spot_diff = (exit_close - close_p) if signal == "CE" else (close_p - exit_close)
                outcome_pts = spot_diff * 0.5
                
            net_pnl = (outcome_pts * LOT_SIZE) - BROKERAGE_PER_TRADE
            trades.append((ts, signal, round(close_p, 2), round(net_pnl, 2)))
            i += exit_step
        else:
            i += 1
            
    total_trades = len(trades)
    wins = len([t for t in trades if t[3] > 0])
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    total_pnl = sum([t[3] for t in trades])
    return total_trades, win_rate, total_pnl, trades

print("=== WITHOUT TRAILING SL (Fixed 15 SL / 50 Tgt / 90m) ===")
print(f"{'EMA Gap':<10} | {'Trades':<8} | {'Win Rate':<10} | {'Net Profit (Rs)':<15}")
print("-" * 52)
for gap in [0, 10, 15, 20]:
    tt, wr, pnl, _ = run_backtest(gap, use_trailing_sl=False)
    print(f"{gap:<10} | {tt:<8} | {wr:>7.2f}% | {pnl:>14,.2f}")

print("\n=== WITH TRAILING SL (+25 pts -> Lock +5 pts) ===")
print(f"{'EMA Gap':<10} | {'Trades':<8} | {'Win Rate':<10} | {'Net Profit (Rs)':<15}")
print("-" * 52)
last_10 = []
for gap in [0, 10, 15, 20]:
    tt, wr, pnl, trade_list = run_backtest(gap, use_trailing_sl=True)
    print(f"{gap:<10} | {tt:<8} | {wr:>7.2f}% | {pnl:>14,.2f}")
    if gap == 15:
        last_10 = trade_list[-10:]

print("\nLast 10 Trades (EMA Gap 15 + Trailing SL):")
for t in last_10:
    print(f"{t[0]} | {t[1]} | Spot: {t[2]} | PnL: {t[3]}")
