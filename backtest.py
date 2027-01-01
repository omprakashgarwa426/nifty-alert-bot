import os
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# 1. CONFIGURATION & PARAMETERS (40K+ EDITION)
# ==========================================
SYMBOL = "^NSEI"
LOT_SIZE = 65
INITIAL_SL = 15.0  # Max Loss: 15 pts (Rs 975/lot)
LOCK_PROFIT_AT = 28.0  # +28 pts aate hi +22 pts profit lock
TRAIL_GAP = 10.0  # +28 ke baad har move par 10 pt tight trail
MAX_TARGET = 90.0  # Max Target: 90 pts (Rs 5,850/lot)
MAX_HOLD_CANDLES = 12  # 60 mins max hold
BROKERAGE_PER_TRADE = 70.0
DELTA = 0.50

# Filters
ADX_THRESHOLD = 19
EMA_GAP_MIN = 14.0
BODY_RATIO_MIN = 0.60
CE_RSI_RANGE = (50, 75)
PE_RSI_RANGE = (25, 46)

# Scaling Rule: Start 1 Lot -> Shift to 2 Lots once profit hits Rs 10,000
SCALE_PROFIT_THRESHOLD = 10000.0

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
# 3. BACKTEST ENGINE (EXPANDED ORB + TREND)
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

  # Morning 15m ORB High/Low (09:15 to 09:30)
  orb_levels = {}
  for date, group in df_5m.groupby(df_5m.index.date):
    morning_candles = group.between_time("09:15", "09:25")
    if len(morning_candles) >= 3:
      orb_h = morning_candles["High"].max()
      orb_l = morning_candles["Low"].min()
      orb_levels[date] = {
          "high": orb_h,
          "low": orb_l,
          "range": orb_h - orb_l,
          "traded": False,
      }

  df = compute_indicators(df_5m, df_15m).dropna()

  trades = []
  in_trade_until = -1

  for i in range(4, len(df) - MAX_HOLD_CANDLES - 2):
    if i <= in_trade_until:
      continue

    row = df.iloc[i]
    curr_date = row.name.date()
    curr_time = row.name.strftime("%H:%M")

    candle_range = row["High"] - row["Low"]
    if candle_range == 0:
      continue
    body_ratio = abs(row["Close"] - row["Open"]) / candle_range

    signal_side = None
    setup_type = None

    # ------------------------------------------
    # ENGINE 1: EXPANDED FILTERED 15M ORB (09:30 - 10:25)
    # ------------------------------------------
    if (
        "09:30" <= curr_time <= "10:25"
        and curr_date in orb_levels
        and not orb_levels[curr_date]["traded"]
    ):
      orb_h = orb_levels[curr_date]["high"]
      orb_l = orb_levels[curr_date]["low"]
      orb_rng = orb_levels[curr_date]["range"]

      if orb_rng <= 110.0 and row["ADX"] >= 19 and body_ratio >= 0.58:
        if (
            row["Close"] > orb_h
            and row["Close"] > row["Open"]
            and row["ST_BULL"]
            and row["TREND_15M"] == "UP"
        ):
          signal_side = "CE"
          setup_type = "ORB"
          orb_levels[curr_date]["traded"] = True
        elif (
            row["Close"] < orb_l
            and row["Close"] < row["Open"]
            and (not row["ST_BULL"])
            and row["TREND_15M"] == "DOWN"
        ):
          signal_side = "PE"
          setup_type = "ORB"
          orb_levels[curr_date]["traded"] = True

    # ------------------------------------------
    # ENGINE 2: DAY TREND CONTINUATION (10:00 - 14:45)
    # ------------------------------------------
    if signal_side is None and ("10:00" <= curr_time <= "14:45"):
      ema_gap = abs(row["EMA20"] - row["EMA50"])
      if (
          row["ADX"] >= ADX_THRESHOLD
          and body_ratio >= BODY_RATIO_MIN
          and ema_gap >= EMA_GAP_MIN
      ):
        swing_high = df["High"].iloc[i - 3 : i].max()
        swing_low = df["Low"].iloc[i - 3 : i].min()

        if (
            row["Close"] > swing_high
            and row["Close"] > row["Open"]
            and row["TREND_15M"] == "UP"
            and row["ST_BULL"]
            and (row["Close"] > row["EMA20"] > row["EMA50"])
            and (CE_RSI_RANGE[0] <= row["RSI"] <= CE_RSI_RANGE[1])
        ):
          signal_side = "CE"
          setup_type = "TREND"

        elif (
            row["Close"] < swing_low
            and row["Close"] < row["Open"]
            and row["TREND_15M"] == "DOWN"
            and (not row["ST_BULL"])
            and (row["Close"] < row["EMA20"] < row["EMA50"])
            and (PE_RSI_RANGE[0] <= row["RSI"] <= PE_RSI_RANGE[1])
        ):
          signal_side = "PE"
          setup_type = "TREND"

    if not signal_side:
      continue

    # ------------------------------------------
    # TRADE EXECUTION
    # ------------------------------------------
    entry_spot = row["Close"]
    current_sl_pts = -INITIAL_SL
    max_favorable_pts = 0.0
    pnl_pts = 0.0
    outcome = "TIME_EXIT"
    exit_idx = i + MAX_HOLD_CANDLES

    for k in range(i + 1, len(df)):
      c = df.iloc[k]
      exit_idx = k

      if c.name.date() != curr_date or c.name.strftime("%H:%M") >= "15:15":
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

      if worst_pts <= current_sl_pts:
        pnl_pts = current_sl_pts
        outcome = "SL" if current_sl_pts < 0 else "LOCKED_PROFIT"
        break

      if best_pts > max_favorable_pts:
        max_favorable_pts = best_pts
        if max_favorable_pts >= LOCK_PROFIT_AT:
          new_sl = max(22.0, max_favorable_pts - TRAIL_GAP)
          if new_sl > current_sl_pts:
            current_sl_pts = new_sl

      if best_pts >= MAX_TARGET:
        pnl_pts = MAX_TARGET
        outcome = "MAX_TARGET"
        break

      if (k - i) >= MAX_HOLD_CANDLES and max_favorable_pts < LOCK_PROFIT_AT:
        move = (
            (c["Close"] - entry_spot)
            if signal_side == "CE"
            else (entry_spot - c["Close"])
        )
        pnl_pts = move * DELTA
        outcome = "TIME_EXIT"
        break

    net_rupees_1lot = (pnl_pts * LOT_SIZE) - BROKERAGE_PER_TRADE
    trades.append({
        "date": row.name.strftime("%Y-%m-%d %H:%M"),
        "type": setup_type,
        "side": signal_side,
        "outcome": outcome,
        "pnl_pts": round(pnl_pts, 2),
        "net_rs": round(net_rupees_1lot, 2),
    })
    in_trade_until = exit_idx

  # ==========================================
  # 4. SUMMARY REPORT (1 LOT vs SMART 2-LOT SCALING)
  # ==========================================
  res_df = pd.DataFrame(trades)
  if res_df.empty:
    print("No trades found.")
    return

  total_trades = len(res_df)
  wins = len(res_df[res_df["net_rs"] > 0])
  losses = len(res_df[res_df["net_rs"] <= 0])
  win_rate = (wins / total_trades) * 100
  net_profit_1lot = res_df["net_rs"].sum()

  # Exit Breakdown Counts
  max_target_hits = len(res_df[res_df["outcome"] == "MAX_TARGET"])
  locked_hits = len(res_df[res_df["outcome"] == "LOCKED_PROFIT"])
  sl_hits = len(res_df[res_df["outcome"] == "SL"])
  time_eod_hits = len(res_df[res_df["outcome"].isin(["TIME_EXIT", "EOD_EXIT"])])

  # Simulate Smart Scaling: Start with 1 Lot; once profit >= 10,000, trade 2 Lots
  cum_pnl = 0.0
  for _, t in res_df.iterrows():
    lots = 2 if cum_pnl >= SCALE_PROFIT_THRESHOLD else 1
    trade_pnl = (t["pnl_pts"] * LOT_SIZE * lots) - (90.0 if lots == 2 else 70.0)
    cum_pnl += trade_pnl

  orb_df = res_df[res_df["type"] == "ORB"]
  trend_df = res_df[res_df["type"] == "TREND"]
  orb_pnl = orb_df["net_rs"].sum() if not orb_df.empty else 0
  trend_pnl = trend_df["net_rs"].sum() if not trend_df.empty else 0

  summary = (
      f"🔥 *NIFTY 40K+ PRO-COMBO BACKTEST (60 DAYS)*\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"📌 *Total Trades:* {total_trades} (ORB: {len(orb_df)} | Trend:"
      f" {len(trend_df)})\n"
      f"✅ *Wins:* {wins} | ❌ *Losses:* {losses}\n"
      f"🎯 *Win Rate:* {win_rate:.2f}%\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"📊 *Exit Breakdown:*\n"
      f"  • Max Target (+90 pts / ₹5,850): *{max_target_hits}*\n"
      f"  • Trail Lock (+22 pts & above): *{locked_hits}*\n"
      f"  • SL Hit (-15 pts): *{sl_hits}*\n"
      f"  • Time / EOD Exit: *{time_eod_hits}*\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"🌅 *Filtered ORB (1 Lot):* ₹{orb_pnl:,.2f}\n"
      f"📈 *Day Trend (1 Lot):* ₹{trend_pnl:,.2f}\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"💰 *Net Profit (Flat 1 Lot):* ₹{net_profit_1lot:,.2f}\n"
      f"🚀 *Smart Scaled (1->2 Lots):* ₹{cum_pnl:,.2f}"
  )

  print(summary)
  send_telegram(summary)


def send_telegram(msg):
  if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
      requests.post(
          url,
          json={
              "chat_id": TELEGRAM_CHAT_ID,
              "text": msg,
              "parse_mode": "Markdown",
          },
          timeout=10,
      )
    except Exception as e:
      print("Telegram error:", e)


if __name__ == "__main__":
  run_backtest()
