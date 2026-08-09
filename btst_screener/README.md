# BTST Stock Screener — NSE India

A local web app that scans **Nifty 50 + Nifty Next 50** stocks and scores them 
for Buy Today Sell Tomorrow (BTST) opportunities using technical analysis.

---

## 🚀 Setup (3 steps)

### 1. Install Python dependencies
```bash
cd btst_screener
pip install -r requirements.txt
```

### 2. Run the app
```bash
python app.py
```

### 3. Open your browser
```
http://localhost:5000
```
Click **▶ Run Scan** — takes ~60–90 seconds to scan 50 stocks.

---

## 📊 How the Score Works (0–100)

| Signal               | Points | What it means                            |
|----------------------|--------|------------------------------------------|
| RSI 40–65            | +20    | Not overbought, momentum is building     |
| Volume surge ≥ 2x    | +25    | Smart money entering — strongest signal  |
| Price > MA9 > MA20   | +15    | Confirmed short-term uptrend             |
| EMA9 > EMA21         | +10    | Bullish EMA alignment                    |
| MACD bullish cross   | +15    | Crossover happened TODAY — very fresh    |
| Near lower BB        | +10    | Mean reversion bounce potential          |
| Small positive move  | +5     | Healthy entry, not extended              |

**Score ≥ 65** = Strong BTST candidate  
**Score 50–64** = Moderate candidate  
**Score < 50** = Skip

---

## 🎯 Entry / Target / Stop Loss Logic

- **Entry**: Current day's close price
- **Target**: Entry + (ATR × 1.5)  → ~1.5x Average True Range upside
- **Stop Loss**: Entry − (ATR × 0.8) → tight stop below noise
- **Risk:Reward**: Shown as ratio (aim for ≥ 1.5:1)

---

## ⚠️ Disclaimer

This tool is for **educational and informational purposes only**.  
It is NOT financial advice. Always do your own research.  
BTST trades carry overnight gap risk. Use stop losses.

---

## 🔧 Customization

- **Add stocks**: Edit `NSE_STOCKS` list in `app.py`
- **Change universe**: Replace `.NS` tickers with `.BO` for BSE, or US tickers
- **Adjust scoring**: Tune weights in `analyze_stock()` function
- **Change ATR multiplier**: Modify `1.5` (target) and `0.8` (SL) in `app.py`
