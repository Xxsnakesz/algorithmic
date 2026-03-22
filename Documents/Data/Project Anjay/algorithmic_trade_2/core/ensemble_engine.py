"""
EnsembleEngine – combines Chronos-2, XGBoost, and LSTM into a single
weighted voting system for directional signals.
"""

import logging
from typing import Dict, Optional, Tuple

import pandas as pd

from config.config import TradingConfig
from core.forecast_engine import ForecastEngine
from core.signal_engine import SignalEngine

logger = logging.getLogger(__name__)


class EnsembleEngine:
    """Weighted voting ensemble: Chronos-2 + XGBoost + LSTM."""

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg
        self.forecast_engine = ForecastEngine(cfg)
        self.signal_engine = SignalEngine(cfg)
        self._xgb = None
        self._lstm = None
        self._load_sub_models()

    # ── model loading ────────────────────────────────────────────────
    def _load_sub_models(self) -> None:
        """Attempt to load XGBoost and LSTM models."""
        try:
            from core.xgboost_engine import XGBoostForecaster
            self._xgb = XGBoostForecaster(self.cfg)
            self._xgb.load()
            logger.info("EnsembleEngine: XGBoost model loaded.")
        except Exception as exc:
            logger.warning("EnsembleEngine: XGBoost not available: %s", exc)
            self._xgb = None

        try:
            from core.lstm_engine import LSTMForecaster
            self._lstm = LSTMForecaster(self.cfg)
            self._lstm.load()
            logger.info("EnsembleEngine: LSTM model loaded.")
        except Exception as exc:
            logger.warning("EnsembleEngine: LSTM not available: %s", exc)
            self._lstm = None

    # ── prediction ───────────────────────────────────────────────────
    def predict(
        self,
        bar: pd.Series,
        close_series: pd.Series,
        df_context: pd.DataFrame,
    ) -> Tuple[int, Dict]:
        """
        Weighted voting from all available models.
        Returns (signal, detail_dict).
        """
        # Chronos-2 vote
        forecast = self.forecast_engine.predict(close_series)
        chronos_vote = self.signal_engine.evaluate(bar, forecast)

        # XGBoost vote
        xgb_vote = 0
        if self._xgb is not None:
            try:
                xgb_vote = self._xgb.predict(bar, df_context)
            except Exception as exc:
                logger.debug("XGBoost predict failed: %s", exc)

        # LSTM vote
        lstm_vote = 0
        if self._lstm is not None:
            try:
                lstm_vote = self._lstm.predict(df_context)
            except Exception as exc:
                logger.debug("LSTM predict failed: %s", exc)

        # Weighted score
        w_chronos = self.cfg.ensemble_chronos_weight
        w_xgb = self.cfg.ensemble_xgb_weight
        w_lstm = self.cfg.ensemble_lstm_weight

        # Normalise weights to active models only
        active_weight = w_chronos
        if self._xgb is not None:
            active_weight += w_xgb
        if self._lstm is not None:
            active_weight += w_lstm

        score = chronos_vote * w_chronos
        if self._xgb is not None:
            score += xgb_vote * w_xgb
        if self._lstm is not None:
            score += lstm_vote * w_lstm

        if active_weight > 0:
            score /= active_weight

        # Threshold
        if score > 0.30:
            final_signal = SignalEngine.LONG
        elif score < -0.30:
            final_signal = SignalEngine.SHORT
        else:
            final_signal = SignalEngine.FLAT

        detail = {
            "chronos_vote": chronos_vote,
            "xgb_vote": xgb_vote,
            "lstm_vote": lstm_vote,
            "ensemble_score": round(score, 4),
            "final_signal": final_signal,
        }

        logger.debug(
            "Ensemble: chronos=%d xgb=%d lstm=%d → score=%.3f → signal=%d",
            chronos_vote, xgb_vote, lstm_vote, score, final_signal,
        )

        return final_signal, detail

    # ── training ─────────────────────────────────────────────────────
    def train_all(self, df: pd.DataFrame) -> None:
        """Train XGBoost and LSTM (Chronos-2 does not need training)."""
        try:
            from core.xgboost_engine import XGBoostForecaster
            xgb = XGBoostForecaster(self.cfg)
            xgb.train(df)
            self._xgb = xgb
            logger.info("EnsembleEngine: XGBoost training complete.")
        except Exception as exc:
            logger.error("EnsembleEngine: XGBoost training failed: %s", exc)

        try:
            from core.lstm_engine import LSTMForecaster
            lstm = LSTMForecaster(self.cfg)
            lstm.train(df)
            self._lstm = lstm
            logger.info("EnsembleEngine: LSTM training complete.")
        except Exception as exc:
            logger.error("EnsembleEngine: LSTM training failed: %s", exc)

    # ── reload ───────────────────────────────────────────────────────
    def load_all(self) -> None:
        """Load all sub-models. Raises RuntimeError if none available."""
        self._load_sub_models()
        if self._xgb is None and self._lstm is None:
            raise RuntimeError(
                "No ensemble sub-models found. "
                "Run 'python main.py train_ensemble' first."
            )
