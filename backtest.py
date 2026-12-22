import yfinance as yf
import pandas as pd

SYMBOL = "^NSEI"
LOT_SIZE = 65
OPTION_SL = 15
OPTION_TARGET = 30
BROKERAGE_PER_TRADE = 50
HOLD_CANDLES = 6  # 6 candles = 30 minutes time exit

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def run_backtest():
    print("Fetching last 60 days of 5-minute Nifty data (V1 + 30-Min Exit)...")
    df = yf.download(SYMBOL, period="60d", interval="5m", progress=False)
    if df.empty:
        print("Data download failed!")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata')
    else:
        df.index = df.index.tz_convert('Asia/Kolkata')

    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['RSI'] = calculate_rsi(df['Close'], 14)

    trades = []
    i = 55
    while i < len(df) - (HOLD_CANDLES + 1):
        row = df.iloc[i]
        ts = df.index[i]

        # Trading Window: 9:30 AM to 2:45 PM IST
        if not ((ts.hour == 9 and ts.minute >= 30) or (10 <= ts.hour <= 13) or (ts.hour == 14 and ts.minute <= 45)):
            i += 1
            continue

        prev_3 = df.iloc[i-3:i]
        open_p, high_p, low_p, close_p = float(row['Open']), float(row['High']), float(row['Low']), float(row['Close'])
        ema20, ema50, rsi = float(row['EMA20']), float(row['EMA50']), float(row['RSI'])

        candle_range = high_p - low_p
        if candle_range == 0:
            i += 1
            continue
        body_ratio = abs(close_p - open_p) / candle_range
        swing_high = float(prev_3['High'].max())
        swing_low = float(prev_3['Low'].min())

        signal = None
        if close_p > open_p and body_ratio >= 0.60 and close_p > swing_high and close_p > ema20 and ema20 > ema50 and (55 <= rsi <= 70):
            signal = "CE"
        elif close_p < open_p and body_ratio >= 0.60 and close_p < swing_low and close_p < ema20 and ema20 < ema50 and (30 <= rsi <= 45):
            signal = "PE"

        if signal:
            outcome_pts = 0
            for j in range(1, HOLD_CANDLES + 1):
                fut = df.iloc[i + j]
                if signal == "CE":
                    if float(fut['Low']) <= close_p - (OPTION_SL * 2):
                        outcome_pts = -OPTION_SL
                        break
                    elif float(fut['High']) >= close_p + (OPTION_TARGET * 2):
                        outcome_pts = OPTION_TARGET
                        break
                else:
                    if float(fut['High']) >= close_p + (OPTION_SL * 2):
                        outcome_pts = -OPTION_SL
                        break
                    elif float(fut['Low']) <= close_p - (OPTION_TARGET * 2):
                        outcome_pts = OPTION_TARGET
                        break
            else:
                exit_close = float(df.iloc[i + HOLD_CANDLES]['Close'])
                spot_diff = (exit_close - close_p) if signal == "CE" else (close_p - exit_close)
                outcome_pts = round(spot_diff * 0.5, 2)

            pnl_rs = (outcome_pts * LOT_SIZE) - BROKERAGE_PER_TRADE
            trades.append({"Date": str(ts), "Type": signal, "Pts": outcome_pts, "Net_PnL": pnl_rs})
            i += HOLD_CANDLES
        else:
            i += 1

    res = pd.DataFrame(trades)
    if res.empty:
        print("No trades found.")
        return

    wins = len(res[res['Net_PnL'] > 0])
    losses = len(res[res['Net_PnL'] <= 0])
    total = len(res)
    win_rate = (wins / total) * 100
    net_profit = res['Net_PnL'].sum()

    print("\n" + "="*45)
    print("   60-DAY NIFTY BACKTEST (V1 + 30-MIN EXIT)")
    print("="*45)
    print(f"Total Trades      : {total}")
    print(f"Winning Trades    : {wins}")
    print(f"Losing Trades     : {losses}")
    print(f"Win Rate          : {win_rate:.2f}%")
    print(f"Net Points        : {res['Pts'].sum():.2f} pts")
    print(f"Net Profit (1 Lot): ₹{net_profit:,.2f} (after ₹50/trade brokerage)")
    print("="*45)

if __name__ == "__main__":
    run_backtest()
