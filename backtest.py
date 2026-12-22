import yfinance as yf
import pandas as pd
import numpy as np

SYMBOL = "^NSEI"
LOT_SIZE = 65          # Nifty lot size
OPTION_SL = 15         # 15 points option SL (~30 Nifty spot points at 0.5 delta)
OPTION_TARGET = 30     # 30 points option Target (~60 Nifty spot points at 0.5 delta)
BROKERAGE_PER_TRADE = 50  # ₹50 brokerage + taxes per trade

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def run_backtest():
    print("Fetching last 60 days of 5-minute Nifty data...")
    df = yf.download(SYMBOL, period="60d", interval="5m", progress=False)
    if df.empty:
        print("Data download failed!")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Convert timezone to IST
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata')
    else:
        df.index = df.index.tz_convert('Asia/Kolkata')

    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['RSI'] = calculate_rsi(df['Close'], 14)

    trades = []
    i = 55
    while i < len(df) - 4:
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
            # Check next 3 candles (15-min time exit) assuming 0.5 ATM delta (Spot 60 pts = Option 30 pts, Spot 30 pts = Option 15 pts)
            outcome_pts = 0
            for j in range(1, 4):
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
                # 15-minute time exit
                exit_close = float(df.iloc[i + 3]['Close'])
                spot_diff = (exit_close - close_p) if signal == "CE" else (close_p - exit_close)
                outcome_pts = round(spot_diff * 0.5, 2)

            pnl_rs = (outcome_pts * LOT_SIZE) - BROKERAGE_PER_TRADE
            trades.append({"Date": str(ts), "Type": signal, "Pts": outcome_pts, "Net_PnL": pnl_rs})
            i += 3  # Skip next 3 candles while in trade
        else:
            i += 1

    res = pd.DataFrame(trades)
    if res.empty:
        print("No trades found in last 60 days.")
        return

    wins = len(res[res['Net_PnL'] > 0])
    losses = len(res[res['Net_PnL'] <= 0])
    total = len(res)
    win_rate = (wins / total) * 100
    net_profit = res['Net_PnL'].sum()

    print("\n" + "="*40)
    print("   60-DAY NIFTY BACKTEST REPORT")
    print("="*40)
    print(f"Total Trades     : {total}")
    print(f"Winning Trades   : {wins}")
    print(f"Losing Trades    : {losses}")
    print(f"Win Rate         : {win_rate:.2f}%")
    print(f"Net Points       : {res['Pts'].sum():.2f} pts")
    print(f"Net Profit (1 Lot): ₹{net_profit:,.2f} (after ₹50/trade brokerage)")
    print("="*40)

if __name__ == "__main__":
    run_backtest()
