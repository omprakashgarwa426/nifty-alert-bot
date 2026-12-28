import os
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# 1. SUPER-RUNNER HIGH-PROFIT CONFIGURATION
# ==========================================
SYMBOL = "^NSEI"
LOT_SIZE = 65
INITIAL_SL = 15.0  # Max Risk: 15 pts (Rs 975)
TRAIL_TRIGGER = 25.0  # +25 pts profit par SL Cost par aayega
TRAIL_DISTANCE = 20.0  # High se 20 pts neeche SL trail hoga (more breathing room)
MAX_TARGET = 120.0  # Max Target: 120 pts (Rs 7,800 -> 1:8 RR)
BROKERAGE_PER_TRADE = 70.0
DELTA = 0.50

# High-Probability Filters (Cut Losses, Keep Runners)
ADX_THRESHOLD = 23
EMA_GAP_MIN = 12.0
BODY_RATIO_MIN = 0.62
CE_RSI_RANGE = (54, 74)
PE_RSI_RANGE = (26, 46)
TRADING_START = "09:45"
TRADING_END = "14:30"

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")


# ==========================================
# 2. INDICATOR CALCULATIONS
# ==========================================
def compute_indicators(df_5m, df_15m):
  df_5m["EMA20"] = df_5m["Close"].ewm(span=20, adjust=False).mean()
  df_5m["EMA50"] = df_5m["Close"].ewm(span=50, adjust=False).mean()

  # RSI (14)
  delta = df_5m["Close"].diff()
  gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
  loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
  rs = gain / loss
  df_5m["RSI"] = 100 - (100 / (1 + rs))

  # ADX (14)
  high, low, close = df_5m["High"], df_5m["Low"], df_5m["Close"]
  plus_dm = high.diff()
  minus_dm = low.diff()
  plus_dm[plus_dm < 0] = 0
  minus_dm[minus_dm > 0] = 0
  minus_dm = abs(minus_dm)

  tr = pd.concat(
      [high - low, abs(high - close.shift(1)), abs(low - close.shift(1))],
      axis=1,
  ).max(axis=1)
  atr = tr.rolling(14).mean()
  plus_di = 100 * (plus_dm.rolling(14).mean() / atr)
  minus_di = 100 * (minus_dm.rolling(14).mean() / atr)
  dx = (abs(plus_di - minus_di) / abs(plus_di + minus_di)) * 100
  df_5m["ADX"] = dx.rolling(14).mean()

  # Supertrend (10, 3)
  hl2 = (high + low) / 2
  atr_st = tr.rolling(10).mean()
  upperband = hl2 + (3 * atr_st)
  lowerband = hl2 - (3 * atr_st)
  st = [True] * len(df_5m)
  for i in range(1, len(df_5m)):
    if close.iloc[i] > upperband.iloc[i - 1]:
      st[i] = True
    elif close.iloc[i] < lowerband.iloc[i - 1]:
      st[i] = False
    else:
      st[i] = st[i - 1]
      if st[i] and lowerband.iloc[i] < lowerband.iloc[i - 1]:
        lowerband.iloc[i] = lowerband.iloc[i - 1]
      if not st[i] and upperband.iloc[i] > upperband.iloc[i - 1]:
        upperband.iloc[i] = upperband.iloc[i - 1]
  df_5m["ST_BULL"] = st

  # 15m Trend Alignment
  df_15m["EMA20_15m"] = df_15m["Close"].ewm(span=20, adjust=False).mean()
  df_15m["EMA50_15m"] = df_15m["Close"].ewm(span=50, adjust=False).mean()
  df_15m["TREND_15M"] = np.where(
      (df_15m["Close"] > df_15m["EMA20_15m"])
      & (df_15m["EMA20_15m"] > df_15m["EMA50_15m"]),
      "UP",
      np.where(
          (df_15m["Close"] < df_15m["EMA20_15m"])
          & (df_15m["EMA20_15m"] < df_15m["EMA50_15m"]),
          "DOWN",
          "SIDEWAYS",
      ),
  )

  df_15m_shifted = df_15m[["TREND_15M"]].shift(1)
  df_5m = pd.merge_asof(
      df_5m.sort_index(),
      df_15m_shifted.sort_index(),
      left_index=True,
      right_index=True,
      direction="backward",
  )
  return df_5m


# ==========================================
# 3. BACKTEST ENGINE (SUPER-RUNNER)
# ==========================================
def run_backtest():
  print("Fetching 60 days Nifty 5m & 15m data...")
  df_5m = yf.download(
      SYMBOL, period="60d", interval="5m", progress=False, auto_adjust=True
  )
  df_15m = yf.download(
      SYMBOL, period="60d", interval="15m", progress=False, auto_adjust=True
  )

  if isinstance(df_5m.columns, pd.MultiIndex):
    df_5m.columns = df_5m.columns.get_level_values(0)
  if isinstance(df_15m.columns, pd.MultiIndex):
    df_15m.columns = df_15m.columns.get_level_values(0)

  df_5m.index = df_5m.index.tz_convert("Asia/Kolkata")
  df_15m.index = df_15m.index.tz_convert("Asia/Kolkata")

  df = compute_indicators(df_5m, df_15m).dropna()

  trades = []
  in_trade_until = -1

  for i in range(4, len(df) - 2):
    if i <= in_trade_until:
      continue

    row = df.iloc[i]
    curr_time = row.name.strftime("%H:%M")

    if not (TRADING_START <= curr_time <= TRADING_END):
      continue

    candle_range = row["High"] - row["Low"]
    if candle_range == 0:
      continue
    body_ratio = abs(row["Close"] - row["Open"]) / candle_range

    if row["ADX"] < ADX_THRESHOLD or body_ratio < BODY_RATIO_MIN:
      continue

    ema_gap = abs(row["EMA20"] - row["EMA50"])
    if ema_gap < EMA_GAP_MIN:
      continue

    # 3-Candle Swing Breakout
    swing_high = df["High"].iloc[i - 3 : i].max()
    swing_low = df["Low"].iloc[i - 3 : i].min()

    signal_side = None

    if (
        row["Close"] > swing_high
        and row["Close"] > row["Open"]
        and row["TREND_15M"] == "UP"
        and row["ST_BULL"]
        and (row["Close"] > row["EMA20"] > row["EMA50"])
        and (CE_RSI_RANGE[0] <= row["RSI"] <= CE_RSI_RANGE[1])
    ):
      signal_side = "CE"

    elif (
        row["Close"] < swing_low
        and row["Close"] < row["Open"]
        and row["TREND_15M"] == "DOWN"
        and (not row["ST_BULL"])
        and (row["Close"] < row["EMA20"] < row["EMA50"])
        and (PE_RSI_RANGE[0] <= row["RSI"] <= PE_RSI_RANGE[1])
    ):
      signal_side = "PE"

    if not signal_side:
      continue

    # Direct Entry at Close of Breakout Candle
    entry_spot = row["Close"]
    current_sl_pts = -INITIAL_SL
    max_favorable_pts = 0.0
    pnl_pts = 0.0
    outcome = "EOD_EXIT"
    exit_idx = i + 1

    for k in range(i + 1, len(df)):
      c = df.iloc[k]
      exit_idx = k

      # End of Day Force Exit at 15:15
      if c.name.date() != row.name.date() or c.name.strftime("%H:%M") >= "15:15":
        move = (
            (c["Close"] - entry_spot)
            if signal_side == "CE"
            else (entry_spot - c["Close"])
        )
        pnl_pts = move * DELTA
        outcome = "EOD_EXIT"
        break

      if signal_side == "CE":
        worst_pts = (c["Low"] - entry_spot) * DELTA
        best_pts = (c["High"] - entry_spot) * DELTA
      else:
        worst_pts = (entry_spot - c["High"]) * DELTA
        best_pts = (entry_spot - c["Low"]) * DELTA

      # Check if SL (Initial or Trailed) is Hit
      if worst_pts <= current_sl_pts:
        pnl_pts = current_sl_pts
        outcome = "SL" if current_sl_pts < 0 else "TRAIL_SL"
        break

      # Update Max Favorable Excursion & Trailing SL
      if best_pts > max_favorable_pts:
        max_favorable_pts = best_pts
        if max_favorable_pts >= TRAIL_TRIGGER:
          new_sl = max(0.0, max_favorable_pts - TRAIL_DISTANCE)
          if new_sl > current_sl_pts:
            current_sl_pts = new_sl

      # Check Max Target Hit
      if best_pts >= MAX_TARGET:
        pnl_pts = MAX_TARGET
        outcome = "MAX_TARGET"
        break

    net_rupees = (pnl_pts * LOT_SIZE) - BROKERAGE_PER_TRADE
    trades.append({
        "date": row.name.strftime("%Y-%m-%d %H:%M"),
        "side": signal_side,
        "outcome": outcome,
        "pnl_pts": round(pnl_pts, 2),
        "net_rs": round(net_rupees, 2),
    })
    in_trade_until = exit_idx

  # ==========================================
  # 4. SUMMARY REPORT
  # ==========================================
  res_df = pd.DataFrame(trades)
  if res_df.empty:
    print("No trades found.")
    return

  total_trades = len(res_df)
  wins = len(res_df[res_df["net_rs"] > 0])
  losses = len(res_df[res_df["net_rs"] < 0])
  win_rate = (wins / total_trades) * 100
  net_profit = res_df["net_rs"].sum()
  best_trade = res_df["net_rs"].max()

  summary = (
      f"🔥 *NIFTY SUPER-RUNNER BACKTEST (60 DAYS)*\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"🔹 *Setup:* ADX>{ADX_THRESHOLD} + Gap>{EMA_GAP_MIN} + 20pt Trail\n"
      f"🔹 *Risk:* 15pt SL | *Max Tgt:* 120pt\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"📌 *Total Trades:* {total_trades}\n"
      f"✅ *Wins:* {wins} | ❌ *Losses:* {losses}\n"
      f"🎯 *Win Rate:* {win_rate:.2f}%\n"
      f"🏆 *Best Single Trade:* ₹{best_trade:,.2f}\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"💰 *Net Profit (1 Lot):* ₹{net_profit:,.2f}"
  )

  print(summary)
  send_telegram(summary)


def send_telegram(msg):
  if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(
        url,
        json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": msg,
            "parse_mode": "Markdown",
        },
    )


if __name__ == "__main__":
  run_backtest()
