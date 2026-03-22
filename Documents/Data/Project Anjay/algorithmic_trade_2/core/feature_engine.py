"""
FeatureEngine – computes technical indicators on OHLCV data.
All calculations use only past/current data (no lookahead).
"""

import logging

import numpy as np
import pandas as pd

from config.config import TradingConfig

logger = logging.getLogger(__name__)


class FeatureEngine:
    """Computes EMA, ATR, rolling ATR average, and optional ADX."""

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add all feature columns in-place and return the dataframe."""
        df = df.copy()
        df = self._ema(df)
        df = self._atr(df)
        df = self._rolling_atr(df)
        if self.cfg.use_adx_filter:
            df = self._adx(df)
        logger.info("FeatureEngine computed indicators on %d bars", len(df))
        return df

    # ── EMA ──────────────────────────────────────────────────────────
    def _ema(self, df: pd.DataFrame) -> pd.DataFrame:
        df["ema_fast"] = df["close"].ewm(span=self.cfg.ema_fast, adjust=False).mean()
        df["ema_slow"] = df["close"].ewm(span=self.cfg.ema_slow, adjust=False).mean()
        return df

    # ── ATR ──────────────────────────────────────────────────────────
    def _atr(self, df: pd.DataFrame) -> pd.DataFrame:
        high = df["high"]
        low = df["low"]
        prev_close = df["close"].shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        df["atr"] = tr.ewm(span=self.cfg.atr_period, adjust=False).mean()
        return df

    # ── Rolling ATR average ──────────────────────────────────────────
    def _rolling_atr(self, df: pd.DataFrame) -> pd.DataFrame:
        df["atr_rolling_avg"] = (
            df["atr"].rolling(window=self.cfg.atr_rolling_window, min_periods=1).mean()
        )
        return df

    # ── ADX (optional) ───────────────────────────────────────────────
    def _adx(self, df: pd.DataFrame) -> pd.DataFrame:
        period = self.cfg.adx_period
        high = df["high"]
        low = df["low"]
        close = df["close"]

        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)

        atr_smooth = tr.ewm(span=period, adjust=False).mean()
        plus_di = 100 * (plus_dm.ewm(span=period, adjust=False).mean() / atr_smooth)
        minus_di = 100 * (minus_dm.ewm(span=period, adjust=False).mean() / atr_smooth)

        dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
        df["adx"] = dx.ewm(span=period, adjust=False).mean()
        return df
