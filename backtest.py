import yfinance as yf
import pandas as pd

SYMBOL = "^NSEI"
LOT_SIZE = 65
OPTION_SL = 15
OPTION_TARGET = 30
BROKERAGE_PER_TRADE = 50
HOLD_CANDLES = 6
MIN_CANDLE_PTS = 15  # Kam se kam 15 point ki breakout candle zaroori

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

print("Fetching last 60 days of 5-minute Nifty data...")
df = yf.download(SYMBOL, period="60d", interval="5m", progress=False)
if df.empty:
    print("Data download failed!")
    exit()

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

if df.index.tz is None:
    df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata')
else:
    df.index = df.index.tz_convert('Asia/Kolkata')

df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
df['RSI'] = calculate_rsi(df['Close'], 14)

def run_backtest(min_ema_gap=0):
    trades = []
    i = 55
    while i < len(df) - (HOLD_CANDLES + 1):
        row = df.iloc[i]
        ts = df.index[i]

        if not ((ts.hour == 9 and ts.minute >= 30) or (10 <= ts.hour <= 13) or (ts.hour == 14 and ts.minute <= 45)):
            i += 1
            continue

        prev_3 = df.iloc[i-3:i]
        open_p, high_p, low_p, close_p = float(row['Open']), float(row['High']), float(row['Low']), float(row['Close'])
        ema20, ema50, rsi = float(row['EMA20']), float(row['EMA50']), float(row['RSI'])

        if abs(ema20 - ema50) < min_ema_gap:
            i += 1
            continue

        candle_range = high_p - low_p
        if candle_range < MIN_CANDLE_PTS:
            i += 1
            continue

        body_ratio = abs(close_p - open_p) / candle_range
        swing_high = float(prev_3['High'].max())
        swing_low = float(prev_3['Low'].min())

        signal = None
        if close_p > open_p and body_ratio >= 0.60 and close_p > swing_high and close_p > ema20 and ema20 > ema50 and 50 <= rsi <= 75:
            signal = "CE"
        elif close_p < open_p and body_ratio >= 0.60 and close_p < swing_low and close_p < ema20 and ema20 < ema50 and 25 <= rsi <= 45:
            signal = "PE"

        if signal:
            outcome_pts = 0
            exit_step = HOLD_CANDLES
            for j in range(1, HOLD_CANDLES + 1):
                fut = df.iloc[i + j]
                if signal == "CE":
                    if float(fut['Low']) <= close_p - (OPTION_SL * 2):
                        outcome_pts = -OPTION_SL
                        exit_step = j
                        break
                    elif float(fut['High']) >= close_p + (OPTION_TARGET * 2):
                        outcome_pts = OPTION_TARGET
                        exit_step = j
                        break
                else:
                    if float(fut['High']) >= close_p + (OPTION_SL * 2):
                        outcome_pts = -OPTION_SL
                        exit_step = j
                        break
                    elif float(fut['Low']) <= close_p - (OPTION_TARGET * 2):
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

print(f"\n{'EMA Gap':<10} | {'Trades':<8} | {'Win Rate':<10} | {'Net Profit (Rs)':<15}")
print("-" * 52)
last_10 = []
for gap in [0, 10, 15, 20]:
    t, wr, pnl, trade_list = run_backtest(gap)
    print(f"{gap:<10} | {t:<8} | {wr:>7.2f}%  | {pnl:>14,.2f}")
    if gap == 0:
        last_10 = trade_list[-10:]

print("\nLast 10 Trades (EMA Gap 0):")
for tr in last_10:
    print(f"{tr[0]} | {tr[1]} | Spot: {tr[2]} | PnL: {tr[3]}")
