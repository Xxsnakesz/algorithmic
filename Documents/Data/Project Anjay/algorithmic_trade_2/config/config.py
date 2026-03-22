"""
Centralized configuration for the XAUUSD Quantitative Trading Framework.
All tunable parameters are defined here.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TradingConfig:
    # ── Asset & Timeframe ────────────────────────────────────────────
    symbol: str = "XAUUSD"
    timeframe: str = "H1"

    # ── Data ─────────────────────────────────────────────────────────
    data_path: str = "data/XAUUSD_H1.csv"
    datetime_col: str = "datetime"
    ohlcv_cols: List[str] = field(
        default_factory=lambda: ["open", "high", "low", "close", "volume"]
    )

    # ── Spread & Slippage (in price units, e.g. dollars for gold) ───
    spread: float = 0.30
    slippage: float = 0.10

    # ── Feature Engine ───────────────────────────────────────────────
    ema_fast: int = 50
    ema_slow: int = 200
    atr_period: int = 14
    atr_rolling_window: int = 30  # rolling average of ATR (in bars)
    adx_period: int = 14
    adx_threshold: float = 20.0
    use_adx_filter: bool = False

    # ── Forecast Engine (Chronos-2) ──────────────────────────────────
    chronos_model_id: str = "amazon/chronos-t5-small"
    forecast_horizon: int = 12
    context_length: int = 512
    num_samples: int = 50           # RunPod A40: 50 | Laptop CPU: turunkan ke 20
    quantile_low: float = 0.10
    quantile_high: float = 0.90
    # device options:
    #   "cuda" → RunPod / GPU server
    #   "mps"  → MacBook Apple Silicon (M1/M2/M3)
    #   "cpu"  → Laptop Intel / VPS tanpa GPU
    device: str = "cuda"

    # ── Signal Engine ────────────────────────────────────────────────
    expected_range_atr_mult: float = 1.2

    # ── Risk Management ──────────────────────────────────────────────
    initial_capital: float = 10_000.0
    risk_per_trade: float = 0.01  # 1%
    min_rr: float = 1.5
    max_open_positions: int = 1
    max_daily_loss: float = 0.03  # 3%
    max_consecutive_losses: int = 3
    volatility_kill_mult: float = 2.5  # ATR > mult * rolling ATR avg

    # ── Trade Management ─────────────────────────────────────────────
    atr_sl_multiplier: float = 1.5
    tp1_rr: float = 1.0
    tp2_rr: float = 1.5
    tp1_close_fraction: float = 0.5  # close 50% at TP1
    use_trailing_stop: bool = True
    trailing_atr_mult: float = 1.0
    move_sl_to_be_after_tp1: bool = True

    # ── Backtest ─────────────────────────────────────────────────────
    commission_per_lot: float = 0.0  # flat commission if any

    # ── Walk-Forward ─────────────────────────────────────────────────
    train_ratio: float = 0.60
    test_ratio: float = 0.20
    forward_ratio: float = 0.20

    # ── Monte Carlo ──────────────────────────────────────────────────
    mc_simulations: int = 1000

    # ── Forward / Live ───────────────────────────────────────────────
    poll_interval_seconds: int = 60
    paper_trade: bool = True
    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None

    # ── Logging ──────────────────────────────────────────────────────
    log_level: str = "INFO"
    output_dir: str = "output"

    # ── OANDA Live Broker ──────────────────────────────────────────────
    oanda_api_key: Optional[str] = None        # OANDA personal access token
    oanda_account_id: Optional[str] = None     # e.g. "001-001-1234567-001"
    oanda_environment: str = "practice"        # "practice" | "live"
    oanda_units_per_lot: int = 100             # 1 lot = 100 troy oz (gold)

    # ── Fine-tuning (Fase 2) ─────────────────────────────────────────
    use_finetuned_model: bool = False
    finetuned_model_path: Optional[str] = None
    finetune_epochs: int = 3
    finetune_lr: float = 1e-4
    finetune_val_ratio: float = 0.1

    # ── Ensemble (Fase 3) ────────────────────────────────────────────
    use_ensemble: bool = False
    ensemble_xgb_path: Optional[str] = "output/xgboost_model.json"
    ensemble_lstm_path: Optional[str] = "output/lstm_model.pt"
    ensemble_lstm_scaler_path: Optional[str] = "output/lstm_scaler.json"
    ensemble_chronos_weight: float = 0.40
    ensemble_xgb_weight: float = 0.35
    ensemble_lstm_weight: float = 0.25

    # ── Macro Filter (Fase 4) ────────────────────────────────────────
    use_macro_filter: bool = False
    macro_data_path: Optional[str] = "data/macro_data.csv"
    dxy_block_threshold: float = 0.005
    vix_high_threshold: float = 25.0
    vix_low_threshold: float = 15.0
