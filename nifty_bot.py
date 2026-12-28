from datetime import datetime
import os
import numpy as np
import pandas as pd
import pytz
import requests
import yfinance as yf

# ==========================================
# 1. CONFIGURATION (40K+ PRO-COMBO LIVE BOT)
# ==========================================
SYMBOL = "^NSEI"
LOT_SIZE = 65
INITIAL_SL = 15.0  # Option SL: 15 pts
LOCK_PROFIT_AT = 28.0  # +28 pts par +22 pts lock
MAX_TARGET = 90.0  # Max Target: 90 pts

# Strategy Filters (Exact match with 40K+ backtest)
ADX_THRESHOLD = 19
EMA_GAP_MIN = 14.0
BODY_RATIO_MIN = 0.60
CE_RSI_RANGE = (50, 75)
PE_RSI_RANGE = (25, 46)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
STATE_FILE = "last_nifty_alert.txt"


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
# 3. LIVE SIGNAL CHECKER
# ==========================================
def check_signal():
  ist = pytz.timezone("Asia/Kolkata")
  now_ist = datetime.now(ist)
  curr_time_str = now_ist.strftime("%H:%M")

  # Market hours check (09:30 to 14:50 IST, Mon-Fri)
  if now_ist.weekday() >= 5 or not ("09:30" <= curr_time_str <= "14:50"):
    print(f"[{curr_time_str} IST] Outside trading window. Skipping.")
    return

  df_5m = yf.download(
      SYMBOL, period="5d", interval="5m", progress=False, auto_adjust=True
  )
  df_15m = yf.download(
      SYMBOL, period="5d", interval="15m", progress=False, auto_adjust=True
  )

  if df_5m.empty or df_15m.empty:
    print("Failed to fetch market data.")
    return

  if isinstance(df_5m.columns, pd.MultiIndex):
    df_5m.columns = df_5m.columns.get_level_values(0)
  if isinstance(df_15m.columns, pd.MultiIndex):
    df_15m.columns = df_15m.columns.get_level_values(0)

  df_5m.index = df_5m.index.tz_convert("Asia/Kolkata")
  df_15m.index = df_15m.index.tz_convert("Asia/Kolkata")

  df = compute_indicators(df_5m, df_15m).dropna()
  if len(df) < 10:
    return

  # Latest completed 5m candle
  last_ts = df.index[-1]
  if (now_ist - last_ts).total_seconds() < 280:
    idx = len(df) - 2
  else:
    idx = len(df) - 1

  row = df.iloc[idx]
  candle_time_id = row.name.strftime("%Y-%m-%d %H:%M")
  candle_hhmm = row.name.strftime("%H:%M")
  today_date = row.name.date()

  # Duplicate alert prevention
  if os.path.exists(STATE_FILE):
    with open(STATE_FILE, "r") as f:
      if f.read().strip() == candle_time_id:
        print(f"Alert already sent for candle {candle_time_id}.")
        return

  candle_range = row["High"] - row["Low"]
  if candle_range == 0:
    return
  body_ratio = abs(row["Close"] - row["Open"]) / candle_range

  signal_side = None
  setup_type = None

  # ------------------------------------------
  # ENGINE 1: MORNING 15M ORB (09:30 - 10:25)
  # ------------------------------------------
  if "09:30" <= candle_hhmm <= "10:25":
    today_df = df[df.index.date == today_date]
    morning_candles = today_df.between_time("09:15", "09:25")
    if len(morning_candles) >= 3:
      orb_h = morning_candles["High"].max()
      orb_l = morning_candles["Low"].min()
      orb_rng = orb_h - orb_l

      if orb_rng <= 110.0 and row["ADX"] >= 19 and body_ratio >= 0.58:
        if (
            row["Close"] > orb_h
            and row["Close"] > row["Open"]
            and row["ST_BULL"]
            and row["TREND_15M"] == "UP"
        ):
          signal_side = "CE"
          setup_type = "🌅 MORNING 15M ORB BREAKOUT"
        elif (
            row["Close"] < orb_l
            and row["Close"] < row["Open"]
            and (not row["ST_BULL"])
            and row["TREND_15M"] == "DOWN"
        ):
          signal_side = "PE"
          setup_type = "🌅 MORNING 15M ORB BREAKDOWN"

  # ------------------------------------------
  # ENGINE 2: DAY TREND CONTINUATION (10:00 - 14:45)
  # ------------------------------------------
  if signal_side is None and ("10:00" <= candle_hhmm <= "14:45"):
    ema_gap = abs(row["EMA20"] - row["EMA50"])
    if (
        row["ADX"] >= ADX_THRESHOLD
        and body_ratio >= BODY_RATIO_MIN
        and ema_gap >= EMA_GAP_MIN
    ):
      swing_high = df["High"].iloc[idx - 3 : idx].max()
      swing_low = df["Low"].iloc[idx - 3 : idx].min()

      if (
          row["Close"] > swing_high
          and row["Close"] > row["Open"]
          and row["TREND_15M"] == "UP"
          and row["ST_BULL"]
          and (row["Close"] > row["EMA20"] > row["EMA50"])
          and (CE_RSI_RANGE[0] <= row["RSI"] <= CE_RSI_RANGE[1])
      ):
        signal_side = "CE"
        setup_type = "📈 DAY TREND BREAKOUT"

      elif (
          row["Close"] < swing_low
          and row["Close"] < row["Open"]
          and row["TREND_15M"] == "DOWN"
          and (not row["ST_BULL"])
          and (row["Close"] < row["EMA20"] < row["EMA50"])
          and (PE_RSI_RANGE[0] <= row["RSI"] <= PE_RSI_RANGE[1])
      ):
        signal_side = "PE"
        setup_type = "📉 DAY TREND BREAKDOWN"

  if not signal_side:
    print(f"[{candle_time_id}] No signal. Spot: {row['Close']:.2f}")
    return

  # ------------------------------------------
  # SEND TELEGRAM ALERT
  # ------------------------------------------
  spot_price = row["Close"]
  atm_strike = round(spot_price / 50) * 50

  msg = (
      f"🚨 *NIFTY 40K+ PRO-COMBO ALERT* 🚨\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"⚡ *Setup:* {setup_type}\n"
      f"🎯 *Action:* BUY *{atm_strike} {signal_side}* (ATM)\n"
      f"🕒 *Candle Time:* {candle_hhmm} IST\n"
      f"📍 *Nifty Spot:* {spot_price:,.2f}\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"📊 *Confirmations:*\n"
      f"• 15m Trend: *{row['TREND_15M']}* | ADX: *{row['ADX']:.1f}*\n"
      f"• RSI: *{row['RSI']:.1f}* | Body: *{body_ratio*100:.0f}%*\n"
      f"━━━━━━━━━━━━━━━━━━━━\n"
      f"🛡️ *Risk Management (1 Lot = 65 Qty):*\n"
      f"• ❌ *Initial SL:* -15 pts (₹975)\n"
      f"• 🔒 *Profit Lock:* +28 pts par SL ko +22 pts par laayein\n"
      f"• 🚀 *Trail / Max Target:* +90 pts (10pt trail)\n"
      f"• ⏳ *Time Exit:* 60 mins (agar +28 pts na aaye)"
  )

  send_telegram(msg)
  with open(STATE_FILE, "w") as f:
    f.write(candle_time_id)
  print(f"Alert sent for {candle_time_id}: {atm_strike} {signal_side}")


# ==========================================
# 4. TELEGRAM SENDER (100% VERIFIED URL)
# ==========================================
def send_telegram(msg):
  if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
    print("Error: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing in Secrets!")
    return

  url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
  response = requests.post(
      url,
      json={
          "chat_id": TELEGRAM_CHAT_ID,
          "text": msg,
          "parse_mode": "Markdown",
      },
  )
  print(f"Telegram API Status: {response.status_code} | {response.text}")


if __name__ == "__main__":
  check_signal()
