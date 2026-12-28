import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import time

# --- CONFIGURATION (BANK NIFTY + ADX FILTER) ---
SYMBOL = "^NSEBANK"
LOT_SIZE = 30
SL_POINTS = 35
TARGET_POINTS = 70
MAX_HOLD_CANDLES = 6  # 30 minutes (6 candles of 5m)
BROKERAGE_PER_TRADE = 50

EMA_FAST = 20
EMA_SLOW = 50
MIN_EMA_GAP = 60
BODY_RATIO_MIN = 0.60
RSI_CE_MIN, RSI_CE_MAX = 50, 75
RSI_PE_MIN, RSI_PE_MAX = 25, 45
ADX_MIN = 20  # Minimum trend strength filter

START_TIME = time(10, 15)
END_TIME = time(14, 45)

def send_telegram(message):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if token and chat_id:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"})

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def compute_adx(df, period=14):
    high = df['High']
    low = df['Low']
    close = df['Close']

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = np.where((plus_dm > minus_dm) & (plus_dm > 0), plus_dm, 0.0)
    minus_dm = np.where((minus_dm > plus_dm) & (minus_dm > 0), minus_dm, 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / atr)
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / atr)

    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).replace([np.inf, -np.inf], np.nan).fillna(0)
    adx = dx.ewm(alpha=1/period, adjust=False).mean()
    return adx

def compute_supertrend(df, period=10, multiplier=3):
    hl2 = (df['High'] + df['Low']) / 2
    tr1 = df['High'] - df['Low']
    tr2 = (df['High'] - df['Close'].shift(1)).abs()
    tr3 = (df['Low'] - df['Close'].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, adjust=False).mean()

    upperband = hl2 + (multiplier * atr)
    lowerband = hl2 - (multiplier * atr)
    supertrend = [True] * len(df)

    for i in range(1, len(df)):
        if df['Close'].iloc[i] > upperband.iloc[i-1]:
            supertrend[i] = True
        elif df['Close'].iloc[i] < lowerband.iloc[i-1]:
            supertrend[i] = False
        else:
            supertrend[i] = supertrend[i-1]
            if supertrend[i] and lowerband.iloc[i] < lowerband.iloc[i-1]:
                lowerband.iloc[i] = lowerband.iloc[i-1]
            if not supertrend[i] and upperband.iloc[i] > upperband.iloc[i-1]:
                upperband.iloc[i] = upperband.iloc[i-1]
    return pd.Series(supertrend, index=df.index)

def run_backtest():
    df_5m = yf.download(SYMBOL, period="60d", interval="5m", progress=False)
    df_15m = yf.download(SYMBOL, period="60d", interval="15m", progress=False)

    if isinstance(df_5m.columns, pd.MultiIndex):
        df_5m.columns = df_5m.columns.get_level_values(0)
    if isinstance(df_15m.columns, pd.MultiIndex):
        df_15m.columns = df_15m.columns.get_level_values(0)

    df_5m.index = df_5m.index.tz_convert("Asia/Kolkata")
    df_15m.index = df_15m.index.tz_convert("Asia/Kolkata")

    # 15m Trend
    df_15m['EMA20_15m'] = df_15m['Close'].ewm(span=20, adjust=False).mean()
    df_15m['EMA50_15m'] = df_15m['Close'].ewm(span=50, adjust=False).mean()
    df_15m['Trend_15m'] = np.where(df_15m['EMA20_15m'] > df_15m['EMA50_15m'], 1, -1)

    # 5m Indicators
    df_5m['EMA20'] = df_5m['Close'].ewm(span=EMA_FAST, adjust=False).mean()
    df_5m['EMA50'] = df_5m['Close'].ewm(span=EMA_SLOW, adjust=False).mean()
    df_5m['EMA_Gap'] = (df_5m['EMA20'] - df_5m['EMA50']).abs()
    df_5m['RSI'] = compute_rsi(df_5m['Close'], 14)
    df_5m['ADX'] = compute_adx(df_5m, 14)
    df_5m['Supertrend_Bull'] = compute_supertrend(df_5m, 10, 3)

    # Candle Body Ratio
    candle_range = df_5m['High'] - df_5m['Low']
    body_size = (df_5m['Close'] - df_5m['Open']).abs()
    df_5m['Body_Ratio'] = np.where(candle_range > 0, body_size / candle_range, 0)

    # Merge 15m Trend onto 5m
    df_5m = pd.merge_asof(
        df_5m.sort_index(),
        df_15m[['Trend_15m']].sort_index(),
        left_index=True,
        right_index=True,
        direction='backward'
    )

    trades = []
    in_trade = False
    trade_type = None
    entry_price = 0
    entry_idx = 0
    entry_time = None

    # Delta approximation for ATM Option (0.50 delta)
    DELTA = 0.50
    INDEX_SL = SL_POINTS / DELTA
    INDEX_TARGET = TARGET_POINTS / DELTA

    for i in range(55, len(df_5m)):
        row = df_5m.iloc[i]
        curr_time = row.name.time()

        if in_trade:
            candles_held = i - entry_idx
            pnl_pts = 0
            exit_reason = ""

            if trade_type == "CE":
                if row['Low'] <= entry_price - INDEX_SL:
                    pnl_pts = -SL_POINTS
                    exit_reason = "SL"
                elif row['High'] >= entry_price + INDEX_TARGET:
                    pnl_pts = TARGET_POINTS
                    exit_reason = "TARGET"
                elif candles_held >= MAX_HOLD_CANDLES or curr_time >= time(15, 15):
                    pnl_pts = (row['Close'] - entry_price) * DELTA
                    exit_reason = "TIME"
            elif trade_type == "PE":
                if row['High'] >= entry_price + INDEX_SL:
                    pnl_pts = -SL_POINTS
                    exit_reason = "SL"
                elif row['Low'] <= entry_price - INDEX_TARGET:
                    pnl_pts = TARGET_POINTS
                    exit_reason = "TARGET"
                elif candles_held >= MAX_HOLD_CANDLES or curr_time >= time(15, 15):
                    pnl_pts = (entry_price - row['Close']) * DELTA
                    exit_reason = "TIME"

            if exit_reason:
                net_rs = (pnl_pts * LOT_SIZE) - BROKERAGE_PER_TRADE
                trades.append({"Time": entry_time, "Type": trade_type, "PnL_Rs": net_rs, "Reason": exit_reason})
                in_trade = False
                continue

        if not in_trade and START_TIME <= curr_time <= END_TIME:
            is_green = row['Close'] > row['Open']
            is_red = row['Close'] < row['Open']

            # CE Condition + ADX > 20
            ce_cond = (
                is_green and
                row['Body_Ratio'] >= BODY_RATIO_MIN and
                row['EMA20'] > row['EMA50'] and
                row['EMA_Gap'] >= MIN_EMA_GAP and
                row['Trend_15m'] == 1 and
                row['Supertrend_Bull'] and
                (RSI_CE_MIN <= row['RSI'] <= RSI_CE_MAX) and
                (row['ADX'] > ADX_MIN)
            )

            # PE Condition + ADX > 20
            pe_cond = (
                is_red and
                row['Body_Ratio'] >= BODY_RATIO_MIN and
                row['EMA20'] < row['EMA50'] and
                row['EMA_Gap'] >= MIN_EMA_GAP and
                row['Trend_15m'] == -1 and
                (not row['Supertrend_Bull']) and
                (RSI_PE_MIN <= row['RSI'] <= RSI_PE_MAX) and
                (row['ADX'] > ADX_MIN)
            )

            if ce_cond:
                in_trade = True
                trade_type = "CE"
                entry_price = row['Close']
                entry_idx = i
                entry_time = row.name
            elif pe_cond:
                in_trade = True
                trade_type = "PE"
                entry_price = row['Close']
                entry_idx = i
                entry_time = row.name

    res_df = pd.DataFrame(trades)
    if res_df.empty:
        send_telegram("⚠️ *Bank Nifty ADX > 20 Backtest:* No trades found.")
        return

    total_trades = len(res_df)
    wins = len(res_df[res_df['PnL_Rs'] > 0])
    win_rate = (wins / total_trades) * 100
    net_profit = res_df['PnL_Rs'].sum()

    report = (
        f"📊 *Bank Nifty Backtest (With ADX > 20)*\n"
        f"• Period: Last 60 Days (5m)\n"
        f"• Total Trades: *{total_trades}*\n"
        f"• Win Rate: *{win_rate:.2f}%*\n"
        f"• Net Profit (after ₹50/trade): *₹{net_profit:,.2f}*\n"
        f"• Baseline (No ADX): 105 trades | 49.52% WR | ₹20,826.86"
    )
    print(report)
    send_telegram(report)

if __name__ == "__main__":
    run_backtest()
