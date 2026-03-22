"""
RiskManager – enforces all capital-preservation rules before a trade
is allowed to open.
"""

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import List

from config.config import TradingConfig

logger = logging.getLogger(__name__)


@dataclass
class RiskState:
    """Mutable state tracked across the trading session."""
    open_positions: int = 0
    consecutive_losses: int = 0
    daily_loss: float = 0.0
    current_date: date = field(default_factory=date.today)
    is_halted: bool = False


class RiskManager:
    """
    Validates every prospective trade against capital-preservation rules.
    Returns True only when *all* checks pass.
    """

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg
        self.state = RiskState()

    # ── public API ───────────────────────────────────────────────────
    def allow_trade(
        self,
        bar_date: date,
        equity: float,
        sl_distance: float,
        projected_rr: float,
        atr: float,
        atr_rolling_avg: float,
    ) -> bool:
        """Run the full rule-chain. Returns True → trade allowed."""
        self._roll_day(bar_date, equity)

        if self.state.is_halted:
            logger.debug("RiskManager: session halted.")
            return False

        if self.state.open_positions >= self.cfg.max_open_positions:
            logger.debug("RiskManager: max open positions reached.")
            return False

        if self.state.consecutive_losses >= self.cfg.max_consecutive_losses:
            logger.debug("RiskManager: max consecutive losses reached.")
            return False

        if abs(self.state.daily_loss) >= self.cfg.max_daily_loss * equity:
            logger.debug("RiskManager: daily loss limit hit.")
            return False

        if projected_rr < self.cfg.min_rr:
            logger.debug(
                "RiskManager: projected RR %.2f < min %.2f",
                projected_rr,
                self.cfg.min_rr,
            )
            return False

        if self._volatility_kill(atr, atr_rolling_avg):
            logger.debug("RiskManager: volatility kill switch triggered.")
            return False

        if not self._news_filter():
            logger.debug("RiskManager: news filter blocked trade.")
            return False

        return True

    def position_size(self, equity: float, sl_distance: float) -> float:
        """PositionSize = (Equity * Risk%) / SL distance."""
        if sl_distance <= 0:
            return 0.0
        return round((equity * self.cfg.risk_per_trade) / sl_distance, 4)

    def record_trade_result(self, pnl: float) -> None:
        """Update running state after a trade closes."""
        if pnl < 0:
            self.state.consecutive_losses += 1
            self.state.daily_loss += abs(pnl)
        else:
            self.state.consecutive_losses = 0
        self.state.open_positions = max(0, self.state.open_positions - 1)

    def on_position_open(self) -> None:
        self.state.open_positions += 1

    def on_position_close(self) -> None:
        self.state.open_positions = max(0, self.state.open_positions - 1)

    # ── internals ────────────────────────────────────────────────────
    def _roll_day(self, bar_date: date, equity: float) -> None:
        """Reset daily counters on new trading day."""
        if bar_date != self.state.current_date:
            self.state.current_date = bar_date
            self.state.daily_loss = 0.0
            if self.state.is_halted:
                self.state.is_halted = False
                logger.info("RiskManager: halt lifted on new day.")

    def _volatility_kill(self, atr: float, atr_avg: float) -> bool:
        if atr_avg <= 0:
            return False
        return atr > self.cfg.volatility_kill_mult * atr_avg

    @staticmethod
    def _news_filter() -> bool:
        """Placeholder – always returns True (no block).
        Replace with a real news-calendar API check."""
        return True
