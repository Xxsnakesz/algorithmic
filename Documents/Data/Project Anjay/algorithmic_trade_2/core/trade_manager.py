"""
TradeManager – computes SL/TP levels, simulates intrabar fills using
High/Low logic, and handles partial closes and trailing stops.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, List

import numpy as np
import pandas as pd

from config.config import TradingConfig

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """Represents a single trade lifecycle."""
    entry_time: pd.Timestamp
    direction: int  # 1=long, -1=short
    entry_price: float
    sl: float
    tp1: float
    tp2: float
    size: float
    status: str = "open"  # open | partial | closed
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    pnl: float = 0.0
    tp1_hit: bool = False
    remaining_size: float = 0.0
    current_sl: float = 0.0

    def __post_init__(self) -> None:
        self.remaining_size = self.size
        self.current_sl = self.sl


class TradeManager:
    """Computes trade levels and simulates intrabar execution."""

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg

    # ── level computation ────────────────────────────────────────────
    def compute_levels(
        self,
        entry_price: float,
        direction: int,
        atr: float,
    ) -> dict:
        """
        Return dict with sl, tp1, tp2, sl_distance, projected_rr.
        """
        sl_distance = atr * self.cfg.atr_sl_multiplier

        if direction == 1:  # LONG
            sl = entry_price - sl_distance
            tp1 = entry_price + sl_distance * self.cfg.tp1_rr
            tp2 = entry_price + sl_distance * self.cfg.tp2_rr
        else:  # SHORT
            sl = entry_price + sl_distance
            tp1 = entry_price - sl_distance * self.cfg.tp1_rr
            tp2 = entry_price - sl_distance * self.cfg.tp2_rr

        projected_rr = self.cfg.tp2_rr  # by construction

        return {
            "sl": round(sl, 2),
            "tp1": round(tp1, 2),
            "tp2": round(tp2, 2),
            "sl_distance": round(sl_distance, 2),
            "projected_rr": projected_rr,
        }

    # ── intrabar simulation ──────────────────────────────────────────
    def simulate_bar(self, trade: Trade, bar: pd.Series) -> Trade:
        """
        Process a single OHLCV bar against an open trade.
        Uses High/Low to determine which level was hit first.
        Returns updated trade (may remain open, become partial, or close).
        """
        if trade.status == "closed":
            return trade

        high = bar["high"]
        low = bar["low"]
        direction = trade.direction

        # ── determine hit order heuristic ────────────────────────────
        # For LONG: if SL is below entry, check low first for SL,
        #           then high for TP.
        # For SHORT: mirror logic.

        if direction == 1:  # LONG
            sl_hit = low <= trade.current_sl
            tp1_hit = high >= trade.tp1 and not trade.tp1_hit
            tp2_hit = high >= trade.tp2

            # worst-case first: if SL hit on same bar as TP, assume SL first
            if sl_hit and not trade.tp1_hit:
                return self._close_trade(trade, bar, trade.current_sl)
            if tp1_hit:
                trade = self._partial_close_tp1(trade, bar)
            if tp2_hit and trade.tp1_hit:
                return self._close_trade(trade, bar, trade.tp2)
            # trailing stop after TP1
            if trade.tp1_hit and sl_hit:
                return self._close_trade(trade, bar, trade.current_sl)

        else:  # SHORT
            sl_hit = high >= trade.current_sl
            tp1_hit = low <= trade.tp1 and not trade.tp1_hit
            tp2_hit = low <= trade.tp2

            if sl_hit and not trade.tp1_hit:
                return self._close_trade(trade, bar, trade.current_sl)
            if tp1_hit:
                trade = self._partial_close_tp1(trade, bar)
            if tp2_hit and trade.tp1_hit:
                return self._close_trade(trade, bar, trade.tp2)
            if trade.tp1_hit and sl_hit:
                return self._close_trade(trade, bar, trade.current_sl)

        # trailing stop update
        if trade.tp1_hit and self.cfg.use_trailing_stop:
            trade = self._update_trailing(trade, bar)

        return trade

    # ── private helpers ──────────────────────────────────────────────
    def _partial_close_tp1(self, trade: Trade, bar: pd.Series) -> Trade:
        """Close a fraction at TP1 and move SL to breakeven."""
        closed_size = trade.size * self.cfg.tp1_close_fraction
        partial_pnl = self._calc_pnl(
            trade.entry_price, trade.tp1, trade.direction, closed_size
        )
        trade.pnl += partial_pnl
        trade.remaining_size = trade.size - closed_size
        trade.tp1_hit = True
        trade.status = "partial"

        if self.cfg.move_sl_to_be_after_tp1:
            trade.current_sl = trade.entry_price  # breakeven

        logger.debug(
            "TP1 hit @ %.2f – partial close %.4f lots, PnL %.2f",
            trade.tp1,
            closed_size,
            partial_pnl,
        )
        return trade

    def _close_trade(
        self, trade: Trade, bar: pd.Series, exit_price: float
    ) -> Trade:
        remaining_pnl = self._calc_pnl(
            trade.entry_price, exit_price, trade.direction, trade.remaining_size
        )
        trade.pnl += remaining_pnl
        trade.exit_price = exit_price
        trade.exit_time = bar.name if isinstance(bar.name, pd.Timestamp) else pd.Timestamp(bar.name)
        trade.status = "closed"
        trade.remaining_size = 0.0
        return trade

    def compute_trailing_sl(self, trade: Trade, bar: pd.Series) -> float:
        """
        Return the new trailing SL price without mutating the trade.
        Used by live engine to send updated SL to broker.
        """
        atr = bar.get("atr", 0)
        trail_dist = atr * self.cfg.trailing_atr_mult
        if trade.direction == 1:
            new_sl = bar["close"] - trail_dist
            return max(trade.current_sl, round(new_sl, 2))
        else:
            new_sl = bar["close"] + trail_dist
            return min(trade.current_sl, round(new_sl, 2))

    def _update_trailing(self, trade: Trade, bar: pd.Series) -> Trade:
        atr = bar.get("atr", 0)
        trail_dist = atr * self.cfg.trailing_atr_mult
        if trade.direction == 1:
            new_sl = bar["close"] - trail_dist
            trade.current_sl = max(trade.current_sl, round(new_sl, 2))
        else:
            new_sl = bar["close"] + trail_dist
            trade.current_sl = min(trade.current_sl, round(new_sl, 2))
        return trade

    @staticmethod
    def _calc_pnl(
        entry: float, exit_price: float, direction: int, size: float
    ) -> float:
        return round((exit_price - entry) * direction * size, 2)
