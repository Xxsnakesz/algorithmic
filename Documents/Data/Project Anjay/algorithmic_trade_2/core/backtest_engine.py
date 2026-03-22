"""
BacktestEngine – bar-by-bar simulation with zero lookahead.
Integrates DataEngine, FeatureEngine, ForecastEngine, SignalEngine,
RiskManager, and TradeManager into a sequential walk-through.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.config import TradingConfig
from core.data_engine import DataEngine
from core.feature_engine import FeatureEngine
from core.forecast_engine import ForecastEngine
from core.signal_engine import SignalEngine
from core.risk_manager import RiskManager
from core.trade_manager import TradeManager, Trade
from core.performance import Performance

logger = logging.getLogger(__name__)


class BacktestEngine:
    """
    Runs a strict bar-by-bar backtest.
    Forecast is called once per bar only when no open position exists.
    """

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg
        self.data_engine = DataEngine(cfg)
        self.feature_engine = FeatureEngine(cfg)
        self.forecast_engine = ForecastEngine(cfg)
        self.signal_engine = SignalEngine(cfg)
        self.risk_manager = RiskManager(cfg)
        self.trade_manager = TradeManager(cfg)
        self.performance = Performance(cfg)
        self.ensemble_engine = None
        if cfg.use_ensemble:
            try:
                from core.ensemble_engine import EnsembleEngine
                self.ensemble_engine = EnsembleEngine(cfg)
            except Exception as exc:
                logger.warning("Ensemble not available, falling back: %s", exc)

    # ── public entry point ───────────────────────────────────────────
    def run(
        self,
        df: Optional[pd.DataFrame] = None,
        label: str = "Backtest",
    ) -> Tuple[List[dict], List[float], Dict[str, float]]:
        """
        Execute a full backtest.  Optionally pass a pre-sliced DataFrame.
        Returns (trade_log, equity_curve, metrics).
        """
        if df is None:
            df = self.data_engine.load()
        df = self.feature_engine.compute(df)

        equity = self.cfg.initial_capital
        equity_curve: List[float] = [equity]
        trade_log: List[dict] = []
        active_trade: Optional[Trade] = None
        open_vote_detail: dict = {}

        # minimum warmup rows for indicators + context
        warmup = max(self.cfg.ema_slow, self.cfg.context_length) + 10

        for i in range(warmup, len(df)):
            bar = df.iloc[i]
            bar_date = bar.name.date() if hasattr(bar.name, "date") else bar.name

            # ── manage open trade ────────────────────────────────────
            if active_trade is not None and active_trade.status != "closed":
                active_trade = self.trade_manager.simulate_bar(active_trade, bar)
                if active_trade.status == "closed":
                    equity += active_trade.pnl
                    self.risk_manager.record_trade_result(active_trade.pnl)
                    self.risk_manager.on_position_close()
                    td = self._trade_to_dict(active_trade)
                    td.update(open_vote_detail)
                    trade_log.append(td)
                    active_trade = None

            # ── try to open new trade ────────────────────────────────
            if active_trade is None:
                close_series = df["close"].iloc[: i + 1]

                if self.ensemble_engine is not None:
                    signal, open_vote_detail = self.ensemble_engine.predict(
                        bar, close_series, df.iloc[: i + 1]
                    )
                else:
                    forecast = self.forecast_engine.predict(close_series)
                    macro_bar = bar if self.cfg.use_macro_filter else None
                    signal = self.signal_engine.evaluate(
                        bar, forecast, macro_bar=macro_bar
                    )
                    open_vote_detail = {}

                if signal != SignalEngine.FLAT:
                    entry_price = self.data_engine.adjusted_entry(
                        bar["close"],
                        "long" if signal == SignalEngine.LONG else "short",
                    )
                    levels = self.trade_manager.compute_levels(
                        entry_price, signal, bar["atr"]
                    )

                    allowed = self.risk_manager.allow_trade(
                        bar_date=bar_date,
                        equity=equity,
                        sl_distance=levels["sl_distance"],
                        projected_rr=levels["projected_rr"],
                        atr=bar["atr"],
                        atr_rolling_avg=bar["atr_rolling_avg"],
                    )

                    if allowed:
                        size = self.risk_manager.position_size(
                            equity, levels["sl_distance"]
                        )
                        if size > 0:
                            active_trade = Trade(
                                entry_time=bar.name,
                                direction=signal,
                                entry_price=entry_price,
                                sl=levels["sl"],
                                tp1=levels["tp1"],
                                tp2=levels["tp2"],
                                size=size,
                            )
                            self.risk_manager.on_position_open()
                            logger.debug(
                                "OPEN %s @ %.2f  SL=%.2f TP1=%.2f TP2=%.2f  size=%.4f",
                                "LONG" if signal == 1 else "SHORT",
                                entry_price,
                                levels["sl"],
                                levels["tp1"],
                                levels["tp2"],
                                size,
                            )

            equity_curve.append(equity)

        # close any dangling trade at last bar
        if active_trade is not None and active_trade.status != "closed":
            last_bar = df.iloc[-1]
            active_trade = self.trade_manager._close_trade(
                active_trade, last_bar, last_bar["close"]
            )
            equity += active_trade.pnl
            self.risk_manager.record_trade_result(active_trade.pnl)
            td = self._trade_to_dict(active_trade)
            td.update(open_vote_detail)
            trade_log.append(td)
            equity_curve.append(equity)

        metrics = self.performance.compute_metrics(trade_log, equity_curve)
        self.performance.print_metrics(label, metrics)

        # save artefacts
        out = Path(self.cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        safe_label = label.replace(" ", "_").replace("/", "_")
        self.performance.save_trade_log(
            trade_log, str(out / f"trades_{safe_label}.csv")
        )
        pd.Series(equity_curve).to_csv(
            str(out / f"equity_{safe_label}.csv"), index=False, header=["equity"]
        )

        return trade_log, equity_curve, metrics

    # ── walk-forward validation ──────────────────────────────────────
    def walk_forward(self) -> None:
        """Split data into train / test / forward and run each."""
        df_full = self.data_engine.load()
        df_full = self.feature_engine.compute(df_full)
        n = len(df_full)

        train_end = int(n * self.cfg.train_ratio)
        test_end = int(n * (self.cfg.train_ratio + self.cfg.test_ratio))

        df_train = df_full.iloc[:train_end].copy()
        df_test = df_full.iloc[train_end:test_end].copy()
        df_fwd = df_full.iloc[test_end:].copy()

        results = {}
        for label, subset in [
            ("Train", df_train),
            ("Test", df_test),
            ("Forward", df_fwd),
        ]:
            if len(subset) < self.cfg.context_length + 50:
                logger.warning("%s set too small (%d bars), skipping.", label, len(subset))
                continue
            self.risk_manager = RiskManager(self.cfg)  # fresh state
            trades, eq, metrics = self.run(df=subset, label=label)
            # Monte Carlo per segment
            mc_metrics = self.performance.monte_carlo(trades, self.cfg.initial_capital)
            metrics.update(mc_metrics)
            results[label] = metrics

        # comparison table
        print("\n" + "=" * 70)
        print("  WALK-FORWARD COMPARISON (with Monte Carlo)")
        print("=" * 70)
        cdf = pd.DataFrame(results).T
        print(cdf.to_string())
        print("=" * 70 + "\n")

    # ── helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _trade_to_dict(t: Trade) -> dict:
        return {
            "entry_time": str(t.entry_time),
            "exit_time": str(t.exit_time),
            "direction": "LONG" if t.direction == 1 else "SHORT",
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "sl": t.sl,
            "tp1": t.tp1,
            "tp2": t.tp2,
            "size": t.size,
            "pnl": t.pnl,
            "tp1_hit": t.tp1_hit,
        }
