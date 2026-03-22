"""
ForwardEngine – real-time / paper-trading loop.
Designed for VPS deployment with optional MT5 + Telegram hooks.
"""

import csv
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from config.config import TradingConfig
from core.data_engine import DataEngine
from core.feature_engine import FeatureEngine
from core.forecast_engine import ForecastEngine
from core.signal_engine import SignalEngine
from core.risk_manager import RiskManager
from core.trade_manager import TradeManager, Trade
from core.broker_engine import OandaBrokerEngine

logger = logging.getLogger(__name__)


class ForwardEngine:
    """
    Runs a continuous forward-test loop.
    In paper-trade mode it simulates fills from the latest bar.
    The loop polls new data at cfg.poll_interval_seconds.
    """

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg
        self.data_engine = DataEngine(cfg)
        self.feature_engine = FeatureEngine(cfg)
        self.forecast_engine = ForecastEngine(cfg)
        self.signal_engine = SignalEngine(cfg)
        self.risk_manager = RiskManager(cfg)
        self.trade_manager = TradeManager(cfg)
        self.equity = cfg.initial_capital
        self.active_trade: Optional[Trade] = None
        self._active_oanda_trade_id: Optional[str] = None  # OANDA trade ID
        self._csv_path = Path(cfg.output_dir) / "forward_trades.csv"
        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_csv()
        self.ensemble_engine = None
        if cfg.use_ensemble:
            try:
                from core.ensemble_engine import EnsembleEngine
                self.ensemble_engine = EnsembleEngine(cfg)
            except Exception as exc:
                logger.warning("Ensemble not available, falling back: %s", exc)

        # Live broker — only when paper_trade=False and OANDA credentials set
        self.broker: Optional[OandaBrokerEngine] = None
        if not cfg.paper_trade:
            if cfg.oanda_api_key and cfg.oanda_account_id:
                try:
                    self.broker = OandaBrokerEngine(cfg)
                    # Sync equity from real account balance
                    self.equity = self.broker.get_equity()
                    logger.info("Live mode: equity from OANDA = %.2f", self.equity)
                except Exception as exc:
                    logger.error("OANDA connection failed: %s — reverting to paper mode.", exc)
                    self.broker = None
            else:
                logger.warning(
                    "paper_trade=False but oanda_api_key/oanda_account_id not set. "
                    "Reverting to paper mode."
                )

    # ── main loop ────────────────────────────────────────────────────
    def run(self) -> None:
        """Blocking infinite loop – run on VPS."""
        logger.info("ForwardEngine started (paper=%s)", self.cfg.paper_trade)
        self._notify("ForwardEngine started.")

        while True:
            try:
                self._tick()
            except KeyboardInterrupt:
                logger.info("ForwardEngine stopped by user.")
                self._notify("ForwardEngine stopped by user.")
                break
            except Exception as exc:
                logger.exception("ForwardEngine error: %s", exc)
                self._notify(f"⚠️ ForwardEngine error: {exc}")
            time.sleep(self.cfg.poll_interval_seconds)

    # ── single tick ──────────────────────────────────────────────────
    def _tick(self) -> None:
        df = self._fetch_latest_data()
        if df is None or len(df) < self.cfg.context_length + 50:
            return

        df = self.feature_engine.compute(df)
        bar = df.iloc[-1]
        bar_date = bar.name.date() if hasattr(bar.name, "date") else datetime.utcnow().date()

        # ── LIVE MODE: sync position state from OANDA ──────────────
        if self.broker is not None:
            self._sync_live_position(bar)
            return  # live path handled entirely inside _sync_live_position

        # ── PAPER MODE: simulate position from bar prices ─────────────
        if self.active_trade is not None and self.active_trade.status != "closed":
            self.active_trade = self.trade_manager.simulate_bar(self.active_trade, bar)
            if self.active_trade.status == "closed":
                self.equity += self.active_trade.pnl
                self.risk_manager.record_trade_result(self.active_trade.pnl)
                self.risk_manager.on_position_close()
                self._log_trade(self.active_trade)
                self._notify(
                    f"CLOSED {'LONG' if self.active_trade.direction == 1 else 'SHORT'} "
                    f"PnL={self.active_trade.pnl:.2f}  Equity={self.equity:.2f}"
                )
                self.active_trade = None

        # try new signal (paper)
        if self.active_trade is None:
            self._try_new_signal(bar, df, bar_date)

    # ── live position sync (OANDA) ───────────────────────────────────
    def _sync_live_position(self, bar: pd.Series) -> None:
        """
        Single-tick logic for LIVE mode.
        1. Ask OANDA what position is actually open.
        2. If position closed externally (SL/TP/manual), record it.
        3. If no position and signal fires, send new order to OANDA.
        """
        try:
            oanda_pos = self.broker.get_open_position()
        except Exception as exc:
            logger.error("Cannot sync OANDA position: %s", exc)
            return

        bar_date = bar.name.date() if hasattr(bar.name, "date") else datetime.utcnow().date()

        # ── Case 1: we THOUGHT there was a position, OANDA says none ──
        # i.e. SL/TP was hit at broker, or user closed manually
        if self.active_trade is not None and oanda_pos is None:
            # Estimate PnL from current bar close vs entry (fallback)
            realized_pnl = float(bar["close"] - self.active_trade.entry_price) * \
                           self.active_trade.direction * self.active_trade.size
            self.active_trade.status = "closed"
            self.active_trade.exit_time = bar.name
            self.active_trade.exit_price = float(bar["close"])
            self.active_trade.pnl = realized_pnl
            # Refresh equity from real account
            try:
                self.equity = self.broker.get_equity()
            except Exception:
                self.equity += realized_pnl
            self.risk_manager.record_trade_result(realized_pnl)
            self.risk_manager.on_position_close()
            self._log_trade(self.active_trade)
            self._notify(
                f"[LIVE] Position closed at broker. "
                f"Est. PnL={realized_pnl:.2f}  Equity={self.equity:.2f}"
            )
            self.active_trade = None
            self._active_oanda_trade_id = None
            return

        # ── Case 2: OANDA has a position, we have no record ───────────
        # i.e. system restarted while a position was open
        if self.active_trade is None and oanda_pos is not None:
            logger.warning(
                "[LIVE] Orphan position found at OANDA: %s avg=%.2f units=%d — tracking it.",
                "LONG" if oanda_pos["direction"] == 1 else "SHORT",
                oanda_pos["avg_price"],
                oanda_pos["units"],
            )
            # Reconstruct Trade object so RiskManager knows we have a position
            entry = oanda_pos["avg_price"]
            direction = oanda_pos["direction"]
            atr = float(bar.get("atr", entry * 0.003))  # fallback ATR
            levels = self.trade_manager.compute_levels(entry, direction, atr)
            self.active_trade = Trade(
                entry_time=bar.name,
                direction=direction,
                entry_price=entry,
                sl=levels["sl"],
                tp1=levels["tp1"],
                tp2=levels["tp2"],
                size=float(oanda_pos["units"]),
            )
            self._active_oanda_trade_id = oanda_pos.get("trade_id")
            self.risk_manager.on_position_open()
            return

        # ── Case 3: position exists at both sides — update trailing SL ─
        if self.active_trade is not None and oanda_pos is not None:
            if self.cfg.use_trailing_stop and self._active_oanda_trade_id:
                updated = self.trade_manager.compute_trailing_sl(
                    self.active_trade, bar
                )
                if updated != self.active_trade.current_sl:
                    try:
                        self.broker.update_sl(
                            self._active_oanda_trade_id, updated
                        )
                        self.active_trade.current_sl = updated
                        logger.debug("[LIVE] Trailing SL updated to %.2f", updated)
                    except Exception as exc:
                        logger.warning("[LIVE] Trailing SL update failed: %s", exc)
            return

        # ── Case 4: no position anywhere — evaluate new signal ─────────
        if self.active_trade is None and oanda_pos is None:
            self._try_new_signal_live(bar, bar_date)

    def _try_new_signal_live(self, bar: pd.Series, bar_date) -> None:
        """Evaluate signal and send order to OANDA if fired."""
        df = self._fetch_latest_data()
        if df is None:
            return
        df = self.feature_engine.compute(df)

        if self.ensemble_engine is not None:
            signal, _ = self.ensemble_engine.predict(bar, df["close"], df)
        else:
            forecast = self.forecast_engine.predict(df["close"])
            macro_bar = bar if self.cfg.use_macro_filter else None
            signal = self.signal_engine.evaluate(bar, forecast, macro_bar=macro_bar)

        if signal == SignalEngine.FLAT:
            return

        direction_str = "long" if signal == SignalEngine.LONG else "short"
        entry_price = float(bar["close"])
        levels = self.trade_manager.compute_levels(entry_price, signal, bar["atr"])

        allowed = self.risk_manager.allow_trade(
            bar_date=bar_date,
            equity=self.equity,
            sl_distance=levels["sl_distance"],
            projected_rr=levels["projected_rr"],
            atr=bar["atr"],
            atr_rolling_avg=bar["atr_rolling_avg"],
        )
        if not allowed:
            return

        # Convert dollar size to OANDA units (lots × units_per_lot)
        size_dollars = self.risk_manager.position_size(self.equity, levels["sl_distance"])
        units = max(1, int(size_dollars * self.cfg.oanda_units_per_lot))

        try:
            trade_id = self.broker.place_order(
                direction=signal,
                units=units,
                sl=levels["sl"],
                tp1=levels["tp1"],
            )
            self.active_trade = Trade(
                entry_time=bar.name,
                direction=signal,
                entry_price=entry_price,
                sl=levels["sl"],
                tp1=levels["tp1"],
                tp2=levels["tp2"],
                size=float(units),
            )
            self._active_oanda_trade_id = trade_id
            self.risk_manager.on_position_open()
            msg = (
                f"[LIVE] OPEN {direction_str.upper()} @ {entry_price:.2f}  "
                f"SL={levels['sl']:.2f} TP1={levels['tp1']:.2f} "
                f"TP2={levels['tp2']:.2f} units={units} trade_id={trade_id}"
            )
            logger.info(msg)
            self._notify(msg)
        except Exception as exc:
            logger.error("[LIVE] place_order failed: %s", exc)
            self._notify(f"⚠️ [LIVE] Order failed: {exc}")

    def _try_new_signal(
        self, bar: pd.Series, df: pd.DataFrame, bar_date
    ) -> None:
        """Evaluate signal and open paper trade if fired."""
        if self.ensemble_engine is not None:
            signal, _ = self.ensemble_engine.predict(bar, df["close"], df)
        else:
            forecast = self.forecast_engine.predict(df["close"])
            macro_bar = bar if self.cfg.use_macro_filter else None
            signal = self.signal_engine.evaluate(bar, forecast, macro_bar=macro_bar)

        if signal == SignalEngine.FLAT:
            return

        direction_str = "long" if signal == SignalEngine.LONG else "short"
        entry_price = self.data_engine.adjusted_entry(bar["close"], direction_str)
        levels = self.trade_manager.compute_levels(entry_price, signal, bar["atr"])

        allowed = self.risk_manager.allow_trade(
            bar_date=bar_date,
            equity=self.equity,
            sl_distance=levels["sl_distance"],
            projected_rr=levels["projected_rr"],
            atr=bar["atr"],
            atr_rolling_avg=bar["atr_rolling_avg"],
        )
        if not allowed:
            return

        size = self.risk_manager.position_size(self.equity, levels["sl_distance"])
        if size > 0:
            self.active_trade = Trade(
                entry_time=bar.name,
                direction=signal,
                entry_price=entry_price,
                sl=levels["sl"],
                tp1=levels["tp1"],
                tp2=levels["tp2"],
                size=size,
            )
            self.risk_manager.on_position_open()
            msg = (
                f"[PAPER] OPEN {direction_str.upper()} @ {entry_price:.2f}  "
                f"SL={levels['sl']:.2f} TP1={levels['tp1']:.2f} "
                f"TP2={levels['tp2']:.2f} size={size:.4f}"
            )
            logger.info(msg)
            self._notify(msg)

    # ── data fetch ───────────────────────────────────────────────────
    def _fetch_latest_data(self) -> Optional[pd.DataFrame]:
        """
        Live mode: fetch candles from OANDA.
        Paper mode: load from CSV.
        """
        try:
            if self.broker is not None:
                return self.broker.fetch_candles(
                    count=self.cfg.context_length + 100
                )
            return self.data_engine.load()
        except Exception as exc:
            logger.error("Failed to fetch data: %s", exc)
            return None

    # ── Telegram ─────────────────────────────────────────────────────
    def _notify(self, message: str) -> None:
        """Send Telegram notification if configured."""
        token = self.cfg.telegram_bot_token
        chat_id = self.cfg.telegram_chat_id
        if not token or not chat_id:
            return
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        try:
            requests.post(url, json={"chat_id": chat_id, "text": message}, timeout=10)
        except Exception as exc:
            logger.warning("Telegram notification failed: %s", exc)

    # ── CSV logging ──────────────────────────────────────────────────
    def _init_csv(self) -> None:
        if not self._csv_path.exists():
            with open(self._csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "entry_time",
                        "exit_time",
                        "direction",
                        "entry_price",
                        "exit_price",
                        "sl",
                        "tp1",
                        "tp2",
                        "size",
                        "pnl",
                    ]
                )

    def _log_trade(self, trade: Trade) -> None:
        with open(self._csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    trade.entry_time,
                    trade.exit_time,
                    "LONG" if trade.direction == 1 else "SHORT",
                    trade.entry_price,
                    trade.exit_price,
                    trade.sl,
                    trade.tp1,
                    trade.tp2,
                    trade.size,
                    trade.pnl,
                ]
            )
