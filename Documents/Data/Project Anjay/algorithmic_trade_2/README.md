# XAUUSD Quantitative Trading Framework (Chronos-2)

Fully production-ready, scalable quantitative trading framework for **XAUUSD** using **Amazon Chronos-2** as the forecasting engine. Prioritizes capital preservation with a hard minimum Risk:Reward of **1:1.5** on every trade.

---

## Project Structure

```
algorithmic_trade_2/
├── config/
│   ├── __init__.py
│   └── config.py            # All tunable parameters
├── core/
│   ├── __init__.py
│   ├── data_engine.py        # OHLCV loading, cleaning, spread/slippage
│   ├── feature_engine.py     # EMA, ATR, ADX indicators
│   ├── forecast_engine.py    # Chronos-2 probabilistic forecasting
│   ├── signal_engine.py      # LONG / SHORT / FLAT signal generation
│   ├── risk_manager.py       # Capital preservation rules
│   ├── trade_manager.py      # SL/TP, partial close, trailing stop
│   ├── backtest_engine.py    # Bar-by-bar backtest + walk-forward
│   ├── forward_engine.py     # Paper / live trading loop
│   └── performance.py        # Metrics, Monte Carlo, reporting
├── data/
│   └── XAUUSD_H1.csv         # Your OHLCV data file
├── output/                    # Auto-generated trade logs & equity curves
├── main.py                    # CLI entry point
├── generate_sample_data.py    # Helper to create synthetic test data
├── requirements.txt
└── README.md
```


---

## Requirements

- Python **3.10+**
- pip

### Platform Compatibility

| Feature | Mac | Windows | Linux | Notes |
|---------|-----|---------|-------|-------|
| **Core framework** | ✅ | ✅ | ✅ | Fully cross-platform |
| **Backtest/Forward test** | ✅ | ✅ | ✅ | All modes supported |
| **GPU acceleration** | ✅ MPS (M1/M2/M3) | ✅ CUDA (NVIDIA) | ✅ CUDA | CPU fallback available |
| **MetaTrader5 integration** | ❌ | ✅ | ❌ | MT5 Python API Windows-only |
| **VPS deployment** | ✅ | ✅ | ✅ Recommended | Ubuntu/Debian preferred |

**Recommended setup:**
- **Development/Testing**: Mac or Windows
- **Production/VPS**: Linux (Ubuntu 20.04+)
- **MT5 Live Trading**: Windows or Windows VPS

### Dependencies

| Package                | Version | Purpose                        |
|------------------------|---------|--------------------------------|
| `torch`               | ≥2.0.0  | PyTorch backend for Chronos-2  |
| `numpy`               | ≥1.24.0 | Numerical computation          |
| `pandas`              | ≥2.0.0  | Data manipulation              |
| `requests`            | ≥2.28.0 | Telegram notifications         |
| `chronos-forecasting` | ≥2.0.0  | Amazon Chronos-2 model (latest) |
| `yfinance`            | ≥0.2.0  | Optional: Download historical data |

---

## Installation

### Mac / Linux

```bash
cd algorithmic_trade_2
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Apple Silicon (M1/M2/M3) GPU support:**  
Edit `config/config.py` → set `device = "mps"` for faster inference.

### Windows

```cmd
cd algorithmic_trade_2
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**NVIDIA GPU support:**  
Install CUDA-enabled PyTorch first: https://pytorch.org/get-started/locally/  
Then edit `config/config.py` → set `device = "cuda"`

> **Note:** `chronos-forecasting` will download the model weights (~300MB) on first run.

---

## Data Preparation

Place your XAUUSD H1 OHLCV CSV at `data/XAUUSD_H1.csv`.

**Required CSV format:**

| datetime            | open    | high    | low     | close   | volume |
|---------------------|---------|---------|---------|---------|--------|
| 2023-01-02 00:00:00 | 1824.50 | 1826.30 | 1822.10 | 1825.00 | 5432   |
| 2023-01-02 01:00:00 | 1825.00 | 1827.80 | 1824.50 | 1826.70 | 3210   |
| ...                 | ...     | ...     | ...     | ...     | ...    |

- Column names must be lowercase: `datetime`, `open`, `high`, `low`, `close`, `volume`
- Datetime must be parseable (ISO format recommended)
- Minimum **600+ bars** recommended (context_length=512 + warmup)

### Generate sample data (for testing)

```bash
python3 generate_sample_data.py
```

This creates 3000 synthetic H1 bars at `data/XAUUSD_H1.csv`.

### Data Sources

#### Option 1: MetaTrader 5 (MT5)

Export historical data from MT5:

1. Open MT5 → Open chart XAUUSD H1
2. Right-click chart → **"Save As"** → Choose CSV format
3. Save to `data/XAUUSD_H1.csv`
4. Rename columns to: `datetime,open,high,low,close,volume`

**Pros:** Most accurate broker data, includes spreads  
**Cons:** Need MT5 account

#### Option 2: TradingView

1. Open XAUUSD chart on TradingView
2. Click **"..."** → **"Export chart data"**
3. Download CSV
4. Rename columns and save to `data/XAUUSD_H1.csv`

**Pros:** Free, easy access  
**Cons:** May have slight differences vs broker data

#### Option 3: Yahoo Finance (yfinance)

Download programmatically using `yfinance` library:

```bash
pip install yfinance
```

```python
import yfinance as yf
import pandas as pd

# Download Gold Futures (GC=F) as proxy for XAUUSD
df = yf.download("GC=F", interval="1h", period="max")
df = df.reset_index()
df.columns = ['datetime', 'open', 'high', 'low', 'close', 'adjclose', 'volume']
df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']]
df.to_csv("data/XAUUSD_H1.csv", index=False)
print(f"Downloaded {len(df)} bars")
```

**Pros:** Free, automated, historical depth  
**Cons:** Futures data (not spot gold), may need conversion

#### Option 4: Broker API (Live)

For production forward testing, integrate your broker's API:

- **MT5 Python API** (Windows only): `pip install MetaTrader5`
- **OANDA API**: `pip install oandapyV20`
- **Interactive Brokers**: `pip install ib_insync`
- **Alpaca** (for gold ETFs): `pip install alpaca-trade-api`

Replace `DataEngine.load()` method to fetch live data instead of CSV.

#### Option 5: Premium Data Providers

- **Polygon.io** — Forex & commodities data
- **Alpha Vantage** — Free tier available
- **Quandl** — Historical metals data
- **IEX Cloud** — Financial data API

---

## Usage

### Run Backtest

```bash
python3 main.py backtest
```

Runs a full bar-by-bar backtest on your data. Outputs:
- Performance metrics printed to terminal
- `output/trades_Full_Backtest.csv` – trade log
- `output/equity_Full_Backtest.csv` – equity curve

### Run Walk-Forward Validation

```bash
python3 main.py walkforward
```

Splits data into Train (60%) / Test (20%) / Forward (20%), runs each separately, and prints a comparison table to validate strategy stability.

### Run Monte Carlo Simulation

```bash
python3 main.py montecarlo
```

Resamples trade outcomes **1000 times** and reports:
- Worst-case drawdown
- 95th percentile drawdown
- Equity variance
- Median final equity

### Run All (Backtest + Walk-Forward + Monte Carlo)

```bash
python3 main.py all
```

### Start Forward Test / Paper Trading

```bash
python3 main.py forward
```

Starts a continuous polling loop that:
- Reads latest data from CSV (replace with live API for production)
- Generates forecasts and signals
- Executes paper trades with full risk management
- Logs trades to `output/forward_trades.csv`
- Sends Telegram notifications (if configured)

Press `Ctrl+C` to stop.

---

## Configuration

All parameters are in [`config/config.py`](config/config.py). Key settings:

```python
# ── Risk Management ──────────────────────
initial_capital   = 10_000.0   # starting equity
risk_per_trade    = 0.01       # 1% risk per trade
min_rr            = 1.5        # minimum Risk:Reward (hard constraint)
max_daily_loss    = 0.03       # 3% max daily drawdown
max_consecutive_losses = 3     # halt after 3 losses in a row

# ── Forecast ─────────────────────────────
chronos_model_id  = "amazon/chronos-t5-small"   # or base/large
forecast_horizon  = 12         # 12 bars ahead
device            = "cpu"      # "cpu" | "cuda" | "mps"

# ── Indicators ───────────────────────────
ema_fast          = 50
ema_slow          = 200
atr_period        = 14
atr_sl_multiplier = 1.5        # SL = entry ± ATR * multiplier

# ── Spread & Slippage ────────────────────
spread            = 0.30       # in price units ($)
slippage          = 0.10

# ── Telegram Alerts ──────────────────────
telegram_bot_token = None      # set your bot token
telegram_chat_id   = None      # set your chat ID
```

### Choosing a Chronos-2 Model

| Model ID                     | Size   | Speed  | Accuracy |
|------------------------------|--------|--------|----------|
| `amazon/chronos-t5-tiny`     | ~30MB  | Fast   | Lower    |
| `amazon/chronos-t5-small`    | ~300MB | Medium | Good     |
| `amazon/chronos-t5-base`     | ~1GB   | Slower | Better   |
| `amazon/chronos-t5-large`    | ~3GB   | Slow   | Best     |

Set `device = "cuda"` if you have an NVIDIA GPU, or `"mps"` on Apple Silicon for faster inference.

---

## Risk Management Rules

| Rule                    | Default | Description                                      |
|-------------------------|---------|--------------------------------------------------|
| Risk per trade          | 1%      | Max capital risked per position                  |
| Minimum R:R             | 1:1.5   | Trade rejected if projected RR < 1.5             |
| Max open positions      | 1       | Only 1 trade at a time                           |
| Max daily loss          | 3%      | Halts trading for the day                        |
| Max consecutive losses  | 3       | Halts until reset on new day                     |
| Volatility kill switch  | 2.5×    | Blocks if ATR > 2.5× rolling ATR average         |
| News filter             | —       | Placeholder ready for API integration            |

**Position sizing:** `Size = (Equity × Risk%) / SL_Distance`

---

## Trade Management

- **SL**: ATR-based (configurable multiplier)
- **TP1**: 1R (partial close 50%, SL moved to breakeven)
- **TP2**: 1.5R (remaining position closed)
- **Trailing stop**: Optional, ATR-based after TP1
- **Intrabar simulation**: Uses High/Low to determine fill order

---

## Telegram Notifications

1. Create a bot via [@BotFather](https://t.me/BotFather)
2. Get your chat ID via [@userinfobot](https://t.me/userinfobot)
3. Set in `config/config.py`:

```python
telegram_bot_token = "your-bot-token"
telegram_chat_id   = "your-chat-id"
```

---

## VPS Deployment

```bash
# On your VPS (Ubuntu example)
sudo apt update && sudo apt install python3-pip python3-venv -y
git clone <your-repo> && cd algorithmic_trade_2
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run as background service
nohup python3 main.py forward > forward.log 2>&1 &

# Or use systemd for auto-restart
```

### systemd service (optional)

Create `/etc/systemd/system/xauusd-bot.service`:

```ini
[Unit]
Description=XAUUSD Trading Bot
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/algorithmic_trade_2
ExecStart=/home/ubuntu/algorithmic_trade_2/venv/bin/python3 main.py forward
Restart=always
RestartSec=30

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable xauusd-bot && sudo systemctl start xauusd-bot
```

---

## MT5 Integration (Production)

For live trading with MetaTrader 5:

### Installation

```bash
pip install MetaTrader5  # Windows only
```

### Implementation

Replace `ForwardEngine._fetch_latest_data()` in [core/forward_engine.py](core/forward_engine.py):

```python
import MetaTrader5 as mt5

def _fetch_latest_data(self) -> Optional[pd.DataFrame]:
    """Fetch live data from MT5."""
    if not mt5.initialize():
        logger.error("MT5 initialize failed")
        return None
    
    # Get last N bars
    rates = mt5.copy_rates_from_pos(
        self.cfg.symbol, 
        mt5.TIMEFRAME_H1, 
        0, 
        self.cfg.context_length + 100
    )
    
    if rates is None or len(rates) == 0:
        return None
    
    df = pd.DataFrame(rates)
    df['datetime'] = pd.to_datetime(df['time'], unit='s')
    df = df.rename(columns={'tick_volume': 'volume'})
    df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']]
    df = df.set_index('datetime')
    
    return df
```

Replace `ForwardEngine.send_mt5_order()` with actual order logic:

```python
def send_mt5_order(self, symbol: str, direction: str, volume: float, 
                   sl: float, tp: float) -> bool:
    """Send order to MT5."""
    order_type = mt5.ORDER_TYPE_BUY if direction == "long" else mt5.ORDER_TYPE_SELL
    
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "sl": sl,
        "tp": tp,
        "deviation": 10,
        "magic": 234000,
        "comment": "Chronos-2 Bot",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    
    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        logger.error(f"Order failed: {result.comment}")
        return False
    
    logger.info(f"Order placed: ticket={result.order}")
    return True
```

### Security Notes

- Store MT5 credentials in environment variables, not in code
- Test thoroughly on **demo account** first
- Use VPS with stable connection
- Monitor logs and Telegram alerts 24/7
- Implement kill switch for unexpected behavior

---

## License

For personal/educational use. Trade at your own risk.
