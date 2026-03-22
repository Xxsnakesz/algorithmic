"""
DataEngine – loads, cleans, and prepares OHLCV data from CSV.
Designed for zero lookahead bias and future live-API pluggability.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.config import TradingConfig

logger = logging.getLogger(__name__)


class DataEngine:
    """Loads and sanitises OHLCV data."""

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg

    # ── public API ───────────────────────────────────────────────────
    def load(self, path: Optional[str] = None) -> pd.DataFrame:
        """Load OHLCV CSV, clean, index, and return a copy."""
        fpath = Path(path or self.cfg.data_path)
        if not fpath.exists():
            raise FileNotFoundError(f"Data file not found: {fpath}")

        df = pd.read_csv(fpath, parse_dates=[self.cfg.datetime_col])
        df = self._standardise_columns(df)
        df = self._clean(df)
        df = self._set_index(df)
        df = self._sort(df)
        logger.info(
            "DataEngine loaded %d bars from %s  [%s → %s]",
            len(df),
            fpath.name,
            df.index[0],
            df.index[-1],
        )

        # Merge macro data if configured (Fase 4)
        if self.cfg.use_macro_filter and self.cfg.macro_data_path:
            df = self._merge_macro(df)

        return df

    # ── spread / slippage helpers ────────────────────────────────────
    def apply_spread(self, price: float, direction: str) -> float:
        """Adjust fill price for spread."""
        half = self.cfg.spread / 2.0
        if direction == "long":
            return price + half  # buy at ask
        return price - half  # sell at bid

    def apply_slippage(self, price: float, direction: str) -> float:
        """Apply random slippage up to cfg.slippage."""
        slip = np.random.uniform(0, self.cfg.slippage)
        if direction == "long":
            return price + slip
        return price - slip

    def adjusted_entry(self, price: float, direction: str) -> float:
        """Entry price adjusted for both spread and slippage."""
        p = self.apply_spread(price, direction)
        p = self.apply_slippage(p, direction)
        return round(p, 2)

    def _merge_macro(self, df: pd.DataFrame) -> pd.DataFrame:
        """Merge pre-fetched macro data with OHLCV using forward-fill."""
        macro_path = Path(self.cfg.macro_data_path)
        if not macro_path.exists():
            logger.warning("Macro data not found at %s, skipping.", macro_path)
            return df
        try:
            macro_df = pd.read_csv(str(macro_path), parse_dates=["datetime"])
            macro_df = macro_df.set_index("datetime").sort_index()
            macro_df = macro_df[~macro_df.index.duplicated(keep="first")]
            macro_cols = macro_df.columns.tolist()
            df = df.join(macro_df, how="left")
            df[macro_cols] = df[macro_cols].ffill()
            logger.info("Merged %d macro columns into OHLCV data.", len(macro_cols))
        except Exception as exc:
            logger.warning("Failed to merge macro data: %s", exc)
        return df

    # ── internals ────────────────────────────────────────────────────
    def _standardise_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df.columns = [c.strip().lower() for c in df.columns]
        rename_map = {}
        for col in df.columns:
            for target in [self.cfg.datetime_col] + self.cfg.ohlcv_cols:
                if col == target or col.startswith(target):
                    rename_map[col] = target
        if rename_map:
            df = df.rename(columns=rename_map)
        return df

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        required = [self.cfg.datetime_col] + self.cfg.ohlcv_cols[:4]  # OHLC min
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        if "volume" not in df.columns:
            df["volume"] = 0
        df = df.dropna(subset=self.cfg.ohlcv_cols[:4])
        df = df[~df.duplicated(subset=self.cfg.datetime_col, keep="first")]
        for c in self.cfg.ohlcv_cols[:4]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=self.cfg.ohlcv_cols[:4])
        return df

    def _set_index(self, df: pd.DataFrame) -> pd.DataFrame:
        df[self.cfg.datetime_col] = pd.to_datetime(df[self.cfg.datetime_col])
        df = df.set_index(self.cfg.datetime_col)
        df.index.name = "datetime"
        return df

    @staticmethod
    def _sort(df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_index()
