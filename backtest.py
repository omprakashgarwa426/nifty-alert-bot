import os
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# 1. CONFIGURATION & PARAMETERS
# ==========================================
SYMBOL = "^NSEI"
LOT_SIZE = 65
SL_POINTS = 15.0  # Option SL (15 pts = Rs 975)
TARGET_POINTS = 30.0  # Option Target (30 pts = Rs 1950 -> 1:2 RR)
MAX_HOLD_CANDLES = 9  # 45 minutes (9 candles of 5m)
BROKERAGE_PER_TRADE = 70.0  # Approx brokerage + taxes per round trade
DELTA = 0.50  # ATM Option Delta approximation

# Strategy Filters
ADX_THRESHOLD = 25
BODY_RATIO_MIN = 0.65
EMA_GAP_MIN = 15.0
CE_RSI_RANGE = (50, 72)
PE_RSI_RANGE = (28, 48)
TRADING_START = "10:15"
TRADING_END = "14:15"

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")


# ==========================================
# 2. INDICATOR CALCULATIONS
# ==========================================
def compute_indicators(df_5m, df_15m):
  # --- 5m Indicators ---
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

  # --- 15m Trend Alignment ---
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

  # Map 15m trend to 5m dataframe safely without lookahead bias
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
# 3. BACKTEST ENGINE (TRENDLINE + RETRACEMENT)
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

  for i in range(5, len(df) - MAX_HOLD_CANDLES - 3):
    if i <= in_trade_until:
      continue

    row = df.iloc[i]
    curr_time = row.name.strftime("%H:%M")

    # Trading window filter
    if not (TRADING_START <= curr_time <= TRADING_END):
      continue

    # Candle body ratio
    candle_range = row["High"] - row["Low"]
    if candle_range == 0:
      continue
    body_ratio = abs(row["Close"] - row["Open"]) / candle_range

    # Check common filters (ADX & Body Ratio)
    if row["ADX"] < ADX_THRESHOLD or body_ratio < BODY_RATIO_MIN:
      continue

    ema_gap = abs(row["EMA20"] - row["EMA50"])
    if ema_gap < EMA_GAP_MIN:
      continue

    signal_side = None

    # --- CE SETUP: Descending Trendline (Lower Highs) Breakout ---
    # Pichhli candles mein lower highs bane hon aur current green candle ne breakout diya ho
    is_ce_trendline = (
        (df["High"].iloc[i - 2] < df["High"].iloc[i - 3])
        and (row["Close"] > row["High"].iloc[i - 2])
        and (row["Close"] > row["Open"])
    )
    if (
        is_ce_trendline
        and row["TREND_15M"] == "UP"
        and row["ST_BULL"]
        and (row["Close"] > row["EMA20"] > row["EMA50"])
        and (CE_RSI_RANGE[0] <= row["RSI"] <= CE_RSI_RANGE[1])
    ):
      signal_side = "CE"

    # --- PE SETUP: Ascending Trendline (Higher Lows) Breakdown ---
    # Pichhli candles mein higher lows bane hon aur current red candle ne breakdown diya ho
    is_pe_trendline = (
        (df["Low"].iloc[i - 2] > df["Low"].iloc[i - 3])
        and (row["Close"] < df["Low"].iloc[i - 2])
        and (row["Close"] < row["Open"])
    )
    if (
        is_pe_trendline
        and row["TREND_15M"] == "DOWN"
        and (not row["ST_BULL"])
        and (row["Close"] < row["EMA20"] < row["EMA50"])
        and (PE_RSI_RANGE[0] <= row["RSI"] <= PE_RSI_RANGE[1])
    ):
      signal_side = "PE"

    if not signal_side:
      continue

    # ==========================================
    # 4. 50% RETRACEMENT ENTRY (NEXT 1-2 CANDLES)
    # ==========================================
    retrace_spot = (row["High"] + row["Low"]) / 2.0
    entry_idx = None
    entry_spot = None

    for j in range(i + 1, min(i + 3, len(df) - MAX_HOLD_CANDLES)):
      next_c = df.iloc[j]
      # Same day check
      if next_c.name.date() != row.name.date():
        break

      if signal_side == "CE":
        # Price pulls back to 50% of breakout candle without breaking breakout low
        if next_c["Low"] <= retrace_spot and next_c["Close"] > row["Low"]:
          entry_idx = j
          entry_spot = retrace_spot
          break
      elif signal_side == "PE":
        # Price pulls back up to 50% of breakdown candle without breaking breakdown high
        if next_c["High"] >= retrace_spot and next_c["Close"] < row["High"]:
          entry_idx = j
          entry_spot = retrace_spot
          break

    if entry_idx is None:
      continue  # Retracement nahi mila toh trade skip

    # ==========================================
    # 5. TRADE SIMULATION (1:2 RR & TIME EXIT)
    # ==========================================
    spot_sl_move = SL_POINTS / DELTA  # 15 / 0.5 = 30 spot points
    spot_tgt_move = TARGET_POINTS / DELTA  # 30 / 0.5 = 60 spot points

    outcome = "TIME_EXIT"
    pnl_pts = 0.0
    exit_idx = entry_idx + MAX_HOLD_CANDLES

    for k in range(entry_idx + 1, min(entry_idx + MAX_HOLD_CANDLES + 1, len(df))):
      c = df.iloc[k]
      # End of day force exit
      if c.name.date() != df.iloc[entry_idx].name.date() or c.name.strftime(
          "%H:%M"
      ) >= "15:15":
        exit_idx = k
        move = (
            (c["Close"] - entry_spot)
            if signal_side == "CE"
            else (entry_spot - c["Close"])
        )
        pnl_pts = move * DELTA
        outcome = "EOD_EXIT"
        break

      if signal_side == "CE":
        if c["Low"] <= (entry_spot - spot_sl_move):
          outcome = "SL"
          pnl_pts = -SL_POINTS
          exit_idx = k
          break
        elif c["High"] >= (entry_spot + spot_tgt_move):
          outcome = "TARGET"
          pnl_pts = TARGET_POINTS
          exit_idx = k
          break
      else:
        if c["High"] >= (entry_spot + spot_sl_move):
          outcome = "SL"
          pnl_pts = -SL_POINTS
          exit_idx = k
          break
        elif c["Low"] <= (entry_spot - spot_tgt_move):
          outcome = "TARGET"
          pnl_pts = TARGET_POINTS
          exit_idx = k
          break

    if outcome == "TIME_EXIT":
      c_last = df.iloc[exit_idx]
      move = (
          (c_last["Close"] - entry_spot)
          if signal_side == "CE"
          else (entry_spot - c_last["Close"])
      )
      pnl_pts = move * DELTA

    net_rupees = (pnl_pts * LOT_SIZE) - BROKERAGE_PER_TRADE
    trades.append({
        "date": df.iloc[entry_idx].name.strftime("%Y-%m-%d %H:%M"),
        "side": signal_side,
        "outcome": outcome,
        "pnl_pts": round(pnl_pts, 2),
        "net_rs": round(net_rupees, 2),
    })
    in_trade_until = exit_idx

  # ==========================================
  # 6. GENERATE SUMMARY & TELEGRAM ALERT
  # ==========================================
  res_df = pd.DataFrame(trades)
  if res_df.empty:
    summary = "⚠️ Koi trade trigger nahi hua. ADX ya Body Ratio thoda relax karein."
    print(summary)
    send_telegram(summary)
    return

  total_trades = len(res_df)
  wins = len(res_df[res_df["net_rs"] > 0])
  losses = total_trades - wins
  win_rate = (wins / total_trades) * 100
  net_profit = res_df["net_rs"].sum()

  tgt_hits = len(res_df[res_df["outcome"] == "TARGET"])
  sl_hits = len(res_df[res_df["outcome"] == "SL"])
  time_exits = len(res_df[~res_df["outcome"].isin(["TARGET", "SL"])])

  summary = (
      f"📊 *NIFTY 5M SNIPER BACKTEST (60 DAYS)*\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"🔹 *Setup:* Trendline + 50% Retracement + ADX>{ADX_THRESHOLD}\n"
      f"🔹 *RR:* 1:2 ({int(SL_POINTS)}pt SL / {int(TARGET_POINTS)}pt Tgt)\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"📌 *Total Trades:* {total_trades}\n"
      f"✅ *Wins:* {wins} | ❌ *Losses:* {losses}\n"
      f"🎯 *Win Rate:* {win_rate:.2f}%\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"🚀 *Target Hits:* {tgt_hits}\n"
      f"🛑 *SL Hits:* {sl_hits}\n"
      f"⏳ *Time/EOD Exits:* {time_exits}\n"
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
