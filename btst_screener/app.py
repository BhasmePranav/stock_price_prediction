"""
BTST (Buy Today Sell Tomorrow) Stock Screener
Uses NSE (National Stock Exchange, India) via yfinance
"""

from flask import Flask, render_template, jsonify
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
import json
import requests

app = Flask(__name__)

# ─── NSE Stock Universe ───────────────────────────────────────────────────────
NSE_EQUITY_CSV_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
SYMBOLS_CACHE_PATH = Path(__file__).parent / "data" / "nse_symbols.json"
SYMBOLS_CACHE_MAX_AGE = timedelta(hours=24)
SCAN_CHUNK_SIZE = 80

# Fallback if NSE list cannot be fetched
FALLBACK_NSE_STOCKS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "BAJFINANCE.NS", "WIPRO.NS", "ONGC.NS", "NTPC.NS",
    "POWERGRID.NS", "TATAMOTORS.NS", "ULTRACEMCO.NS", "NESTLEIND.NS",
    "TECHM.NS", "HCLTECH.NS", "INDUSINDBK.NS", "JSWSTEEL.NS", "TATASTEEL.NS",
    "ADANIENT.NS", "ADANIPORTS.NS", "BAJAJFINSV.NS", "DIVISLAB.NS",
    "DRREDDY.NS", "EICHERMOT.NS", "GRASIM.NS", "HEROMOTOCO.NS", "HINDALCO.NS",
    "APOLLOHOSP.NS", "BAJAJ-AUTO.NS", "BPCL.NS", "BRITANNIA.NS", "CIPLA.NS",
    "COALINDIA.NS", "HDFCLIFE.NS", "SBILIFE.NS", "SHRIRAMFIN.NS",
    "TATACONSUM.NS", "VEDL.NS", "GODREJCP.NS",
]

_nse_stocks_cache = None


def fetch_nse_symbols_from_nse():
    """Download all NSE equity symbols (EQ series) from official NSE archive."""
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    response = requests.get(NSE_EQUITY_CSV_URL, headers=headers, timeout=45)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text))
    df.columns = df.columns.str.strip()
    eq_mask = df["SERIES"].astype(str).str.strip() == "EQ"
    symbols = df.loc[eq_mask, "SYMBOL"].astype(str).str.strip()
    return sorted(symbols.unique().tolist())


def load_symbols_cache():
    if not SYMBOLS_CACHE_PATH.exists():
        return None
    try:
        with open(SYMBOLS_CACHE_PATH, encoding="utf-8") as f:
            data = json.load(f)
        fetched_at = datetime.fromisoformat(data["fetched_at"])
        if datetime.now() - fetched_at > SYMBOLS_CACHE_MAX_AGE:
            return None
        return data["symbols"]
    except Exception:
        return None


def save_symbols_cache(symbols):
    SYMBOLS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SYMBOLS_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "fetched_at": datetime.now().isoformat(),
                "count": len(symbols),
                "symbols": symbols,
            },
            f,
        )


def get_nse_stocks(refresh=False):
    """Return all NSE EQ tickers in yfinance format (SYMBOL.NS)."""
    global _nse_stocks_cache
    if _nse_stocks_cache and not refresh:
        return _nse_stocks_cache

    symbols = None if refresh else load_symbols_cache()
    if not symbols:
        try:
            symbols = fetch_nse_symbols_from_nse()
            save_symbols_cache(symbols)
            print(f"Loaded {len(symbols)} NSE equity symbols")
        except Exception as e:
            print(f"Failed to fetch NSE symbol list ({e}); using fallback list")
            symbols = [t.replace(".NS", "") for t in FALLBACK_NSE_STOCKS]

    _nse_stocks_cache = [f"{symbol}.NS" for symbol in symbols]
    return _nse_stocks_cache


# ─── BTST Scoring Algorithm ───────────────────────────────────────────────────

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_atr(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def estimate_days_to_target(close, target_distance):
    """Estimate trading days to reach target from recent avg daily move."""
    avg_daily_move = float(close.diff().abs().tail(20).mean())
    if avg_daily_move <= 0 or np.isnan(avg_daily_move):
        return None
    return round(target_distance / avg_daily_move, 1)


def format_target_duration(days):
    if days is None or (isinstance(days, float) and np.isnan(days)):
        return "N/A"
    if days < 1:
        return "< 1 day"
    if days == 1:
        return "1 day"
    if days == int(days):
        return f"{int(days)} days"
    return f"{days:.1f} days"


def analyze_dataframe(ticker, df):
    try:
        if df is None or df.empty or len(df) < 20:
            return None

        close = df["Close"]
        high  = df["High"]
        low   = df["Low"]
        volume = df["Volume"]

        # ── Indicators ──────────────────────────────────────────────────────
        rsi = compute_rsi(close).iloc[-1]
        atr = compute_atr(high, low, close).iloc[-1]

        ma9  = close.rolling(9).mean().iloc[-1]
        ma20 = close.rolling(20).mean().iloc[-1]
        ma50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else ma20

        ema9  = close.ewm(span=9).mean().iloc[-1]
        ema21 = close.ewm(span=21).mean().iloc[-1]

        vol_avg20 = volume.rolling(20).mean().iloc[-1]
        vol_today = volume.iloc[-1]
        vol_ratio = vol_today / vol_avg20 if vol_avg20 > 0 else 1

        price_today    = float(close.iloc[-1])
        price_prev     = float(close.iloc[-2])
        price_3d_ago   = float(close.iloc[-3])

        day_change_pct  = ((price_today - price_prev) / price_prev) * 100
        three_day_trend = ((price_today - price_3d_ago) / price_3d_ago) * 100

        # Bollinger Bands
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_upper = (bb_mid + 2 * bb_std).iloc[-1]
        bb_lower = (bb_mid - 2 * bb_std).iloc[-1]
        bb_width = ((bb_upper - bb_lower) / float(bb_mid.iloc[-1])) * 100

        # MACD
        macd_line   = close.ewm(span=12).mean() - close.ewm(span=26).mean()
        signal_line = macd_line.ewm(span=9).mean()
        macd_hist   = (macd_line - signal_line).iloc[-1]
        macd_prev   = (macd_line - signal_line).iloc[-2]
        macd_cross  = macd_hist > 0 and macd_prev <= 0  # Bullish crossover today

        # ── BTST Scoring (0–100) ─────────────────────────────────────────────
        score = 0
        signals = []

        # 1. RSI in sweet zone (40–65) — not overbought, not oversold
        if 40 <= rsi <= 65:
            score += 20
            signals.append(f"RSI {rsi:.1f} in ideal zone")
        elif 35 <= rsi < 40:
            score += 10
            signals.append(f"RSI {rsi:.1f} recovering")

        # 2. Volume surge (smart money entering)
        if vol_ratio >= 2.0:
            score += 25
            signals.append(f"Volume surge {vol_ratio:.1f}x avg")
        elif vol_ratio >= 1.5:
            score += 15
            signals.append(f"Above-avg volume {vol_ratio:.1f}x")

        # 3. Price above short-term MAs (trend confirmation)
        if price_today > ma9 > ma20:
            score += 15
            signals.append("Price > MA9 > MA20 (uptrend)")
        elif price_today > ma9:
            score += 8
            signals.append("Price above MA9")

        # 4. EMA bullish alignment
        if ema9 > ema21:
            score += 10
            signals.append("EMA9 > EMA21 (bullish)")

        # 5. MACD bullish crossover today
        if macd_cross:
            score += 15
            signals.append("MACD bullish crossover today!")
        elif macd_hist > 0:
            score += 7
            signals.append("MACD positive")

        # 6. Price near lower BB (mean reversion potential)
        bb_position = (price_today - bb_lower) / (bb_upper - bb_lower) if (bb_upper - bb_lower) > 0 else 0.5
        if 0.1 <= bb_position <= 0.4:
            score += 10
            signals.append("Near BB lower band (bounce zone)")

        # 7. Day change: small positive is ideal for BTST entry
        if 0.5 <= day_change_pct <= 3.0:
            score += 5
            signals.append(f"Today +{day_change_pct:.1f}% (healthy move)")
        elif day_change_pct < 0 and day_change_pct > -2:
            score += 8
            signals.append(f"Slight dip {day_change_pct:.1f}% (entry opp)")

        # ── Targets & Stop Loss ──────────────────────────────────────────────
        atr_val = float(atr)
        entry_price  = price_today
        target_price = round(entry_price + (atr_val * 1.5), 2)   # 1.5x ATR target
        stop_loss    = round(entry_price - (atr_val * 0.8), 2)    # 0.8x ATR SL
        risk_reward  = round((target_price - entry_price) / max(entry_price - stop_loss, 0.01), 2)
        potential_pct = round(((target_price - entry_price) / entry_price) * 100, 2)
        target_distance = target_price - entry_price
        days_to_target = estimate_days_to_target(close, target_distance)

        return {
            "ticker": ticker.replace(".NS", ""),
            "price": round(price_today, 2),
            "score": min(score, 100),
            "rsi": round(float(rsi), 1),
            "volume_ratio": round(vol_ratio, 2),
            "day_change": round(day_change_pct, 2),
            "three_day_trend": round(three_day_trend, 2),
            "macd_crossover": bool(macd_cross),
            "entry": round(entry_price, 2),
            "target": target_price,
            "stop_loss": stop_loss,
            "risk_reward": risk_reward,
            "potential_pct": potential_pct,
            "days_to_target": days_to_target,
            "target_duration": format_target_duration(days_to_target),
            "signals": signals,
            "bb_position_pct": round(bb_position * 100, 1),
            "atr": round(atr_val, 2),
        }

    except Exception as e:
        print(f"Error analyzing {ticker}: {e}")
        return None


def extract_ticker_frame(batch_df, ticker):
    if batch_df is None or batch_df.empty:
        return None

    if not isinstance(batch_df.columns, pd.MultiIndex):
        df = batch_df.dropna(how="all")
        return df if len(df) >= 20 else None

    tickers_in_batch = batch_df.columns.get_level_values(0).unique()
    if ticker not in tickers_in_batch:
        return None

    df = batch_df[ticker].dropna(how="all")
    return df if len(df) >= 20 else None


def analyze_stock(ticker):
    df = yf.download(ticker, period="60d", interval="1d", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return analyze_dataframe(ticker, df)


def scan_stocks(tickers):
    """Scan stocks in batches to handle the full NSE universe efficiently."""
    results = []
    total = len(tickers)

    for start in range(0, total, SCAN_CHUNK_SIZE):
        chunk = tickers[start:start + SCAN_CHUNK_SIZE]
        try:
            batch = yf.download(
                chunk,
                period="60d",
                interval="1d",
                progress=False,
                auto_adjust=True,
                group_by="ticker",
                threads=True,
            )
        except Exception as e:
            print(f"Batch download failed ({start}-{start + len(chunk)}): {e}")
            batch = None

        if batch is None or batch.empty:
            for ticker in chunk:
                data = analyze_stock(ticker)
                if data:
                    results.append(data)
            continue

        if len(chunk) == 1:
            df = batch.copy()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(-1)
            data = analyze_dataframe(chunk[0], df)
            if data:
                results.append(data)
            continue

        for ticker in chunk:
            df = extract_ticker_frame(batch, ticker)
            if df is None:
                continue
            data = analyze_dataframe(ticker, df)
            if data:
                results.append(data)

        print(f"Scanned {min(start + len(chunk), total)}/{total} stocks...")

    return results


def get_market_breadth():
    """Quick Nifty 50 index check for overall market mood"""
    try:
        nifty = yf.download("^NSEI", period="5d", interval="1d", progress=False, auto_adjust=True)
        if isinstance(nifty.columns, pd.MultiIndex):
            nifty.columns = nifty.columns.get_level_values(0)
        if len(nifty) >= 2:
            chg = ((float(nifty["Close"].iloc[-1]) - float(nifty["Close"].iloc[-2])) /
                   float(nifty["Close"].iloc[-2])) * 100
            return {
                "nifty_price": round(float(nifty["Close"].iloc[-1]), 2),
                "nifty_change": round(chg, 2),
                "sentiment": "Bullish" if chg > 0.3 else "Bearish" if chg < -0.3 else "Neutral"
            }
    except:
        pass
    return {"nifty_price": "N/A", "nifty_change": 0, "sentiment": "Unknown"}


# ─── Flask Routes ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/universe")
def universe():
    tickers = get_nse_stocks()
    return jsonify({
        "count": len(tickers),
        "source": "NSE EQUITY_L (EQ series)",
    })


@app.route("/api/scan")
def scan():
    tickers = get_nse_stocks()
    results = scan_stocks(tickers)

    # Sort by score descending
    results.sort(key=lambda x: x["score"], reverse=True)

    market = get_market_breadth()
    top_picks = [r for r in results if r["score"] >= 50]

    return jsonify({
        "market": market,
        "stocks": results,
        "top_picks": top_picks,
        "scan_time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "total_scanned": len(results),
        "universe_size": len(tickers),
    })


@app.route("/api/stock/<ticker>")
def stock_detail(ticker):
    data = analyze_stock(ticker + ".NS")
    if data:
        return jsonify(data)
    return jsonify({"error": "Could not fetch data"}), 404


if __name__ == "__main__":
    print("\n🚀 BTST Stock Screener starting...")
    stocks = get_nse_stocks()
    print(f"📈 Universe: {len(stocks)} NSE equities (EQ series)")
    print("📊 Open http://localhost:8080 in your browser\n")
    app.run(debug=True, port=8080)
Have you ever been repatriated from any country back to India?*