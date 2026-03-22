"""
SignalEngine – combines forecast output with technical indicators
to produce directional trading signals.
"""

import logging
from typing import Optional

import pandas as pd

from config.config import TradingConfig
from core.forecast_engine import ForecastResult

logger = logging.getLogger(__name__)


class SignalEngine:
    """Generates LONG / SHORT / FLAT signals per bar."""

    LONG = 1
    SHORT = -1
    FLAT = 0

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg

    def evaluate(
        self,
        bar: pd.Series,
        forecast: ForecastResult,
        macro_bar: Optional[pd.Series] = None,
    ) -> int:
        """
        Return signal for a single bar given current indicators and forecast.

        Parameters
        ----------
        bar : pd.Series
            A single row of the feature-enriched dataframe
            (must contain close, ema_fast, ema_slow, atr, and optionally adx).
        forecast : ForecastResult
            Output of ForecastEngine.predict().
        macro_bar : pd.Series, optional
            Bar with macro columns (dxy_*, vix_*, cot_*) if macro filter enabled.

        Returns
        -------
        int  (LONG=1, SHORT=-1, FLAT=0)
        """
        price = bar["close"]
        ema_fast = bar["ema_fast"]
        ema_slow = bar["ema_slow"]
        atr = bar["atr"]
        slope = forecast.slope
        exp_range = forecast.expected_range

        # optional ADX filter
        if self.cfg.use_adx_filter:
            adx = bar.get("adx", 0.0)
            if adx < self.cfg.adx_threshold:
                return self.FLAT

        # VIX regime filter: block all in HIGH, relax range in LOW
        range_mult = self.cfg.expected_range_atr_mult
        if macro_bar is not None and "vix_regime" in macro_bar.index:
            if macro_bar["vix_regime"] == "HIGH":
                logger.debug("Macro: VIX HIGH regime, blocking all signals.")
                return self.FLAT
            if macro_bar["vix_regime"] == "LOW":
                range_mult = 1.0

        range_ok = exp_range > range_mult * atr

        signal = self.FLAT

        # ── LONG conditions ──────────────────────────────────────────
        if (
            slope > 0
            and price > ema_slow
            and ema_fast > ema_slow
            and range_ok
        ):
            signal = self.LONG

        # ── SHORT conditions ─────────────────────────────────────────
        elif (
            slope < 0
            and price < ema_slow
            and ema_fast < ema_slow
            and range_ok
        ):
            signal = self.SHORT

        if signal == self.FLAT:
            return self.FLAT

        # ── Macro filters (DXY + COT) ───────────────────────────────
        if macro_bar is not None:
            signal = self._apply_macro_filters(signal, slope, atr, macro_bar)

        return signal

    def _apply_macro_filters(
        self,
        signal: int,
        slope: float,
        atr: float,
        macro_bar: pd.Series,
    ) -> int:
        """Apply DXY and COT macro filters to the signal."""
        # DXY filter: gold typically inverse to dollar
        if "dxy_return_1d" in macro_bar.index:
            dxy_ret = macro_bar["dxy_return_1d"]
            if not pd.isna(dxy_ret):
                if signal == self.LONG and dxy_ret > self.cfg.dxy_block_threshold:
                    logger.debug("Macro: DXY strengthening (%.4f), blocking LONG.", dxy_ret)
                    return self.FLAT
                if signal == self.SHORT and dxy_ret < -self.cfg.dxy_block_threshold:
                    logger.debug("Macro: DXY weakening (%.4f), blocking SHORT.", dxy_ret)
                    return self.FLAT

        # COT filter: tighten slope requirement if institutional positioning disagrees
        if "cot_positioning_bias" in macro_bar.index:
            cot_bias = macro_bar["cot_positioning_bias"]
            if not pd.isna(cot_bias):
                slope_threshold = atr * 0.05  # base minimum slope
                if signal == self.LONG and cot_bias == -1:
                    if abs(slope) < slope_threshold * 1.5:
                        logger.debug("Macro: COT against LONG, slope too weak.")
                        return self.FLAT
                if signal == self.SHORT and cot_bias == 1:
                    if abs(slope) < slope_threshold * 1.5:
                        logger.debug("Macro: COT against SHORT, slope too weak.")
                        return self.FLAT

        return signal
