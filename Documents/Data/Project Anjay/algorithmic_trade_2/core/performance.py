"""
Performance – computes backtest metrics and Monte Carlo simulation.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.config import TradingConfig

logger = logging.getLogger(__name__)


class Performance:
    """Post-trade analytics."""

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg

    # ── core metrics ─────────────────────────────────────────────────
    def compute_metrics(
        self,
        trades: List[dict],
        equity_curve: List[float],
    ) -> Dict[str, float]:
        if not trades:
            return self._empty_metrics()

        pnls = np.array([t["pnl"] for t in trades])
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]

        winrate = len(wins) / len(pnls) if len(pnls) > 0 else 0.0
        avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
        avg_loss = float(np.mean(np.abs(losses))) if len(losses) > 0 else 0.0
        profit_factor = (
            float(np.sum(wins) / np.sum(np.abs(losses)))
            if len(losses) > 0 and np.sum(np.abs(losses)) > 0
            else float("inf")
        )
        expectancy = float(np.mean(pnls))

        eq = np.array(equity_curve)
        returns = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([0.0])
        sharpe = self._sharpe(returns)
        sortino = self._sortino(returns)
        max_dd = self._max_drawdown(eq)
        risk_of_ruin = self._risk_of_ruin(winrate, avg_win, avg_loss)

        metrics = {
            "total_trades": len(pnls),
            "wins": len(wins),
            "losses": len(losses),
            "winrate": round(winrate, 4),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "profit_factor": round(profit_factor, 4),
            "expectancy": round(expectancy, 2),
            "sharpe_ratio": round(sharpe, 4),
            "sortino_ratio": round(sortino, 4),
            "max_drawdown": round(max_dd, 4),
            "total_pnl": round(float(np.sum(pnls)), 2),
            "risk_of_ruin": round(risk_of_ruin, 6),
        }
        return metrics

    # ── Monte Carlo ──────────────────────────────────────────────────
    def monte_carlo(
        self,
        trades: List[dict],
        initial_capital: float,
    ) -> Dict[str, float]:
        if not trades:
            return {
                "mc_worst_dd": 0.0,
                "mc_95_dd": 0.0,
                "mc_equity_variance": 0.0,
            }

        pnls = np.array([t["pnl"] for t in trades])
        n_sims = self.cfg.mc_simulations
        n_trades = len(pnls)

        max_dds = np.zeros(n_sims)
        final_equities = np.zeros(n_sims)

        for i in range(n_sims):
            sampled = np.random.choice(pnls, size=n_trades, replace=True)
            eq = initial_capital + np.cumsum(sampled)
            eq = np.insert(eq, 0, initial_capital)
            running_max = np.maximum.accumulate(eq)
            dd = (running_max - eq) / running_max
            max_dds[i] = np.max(dd)
            final_equities[i] = eq[-1]

        return {
            "mc_worst_dd": round(float(np.max(max_dds)), 4),
            "mc_95_dd": round(float(np.percentile(max_dds, 95)), 4),
            "mc_equity_variance": round(float(np.var(final_equities)), 2),
            "mc_median_final_equity": round(float(np.median(final_equities)), 2),
            "mc_5th_pct_equity": round(float(np.percentile(final_equities, 5)), 2),
        }

    # ── helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _sharpe(returns: np.ndarray, risk_free: float = 0.0) -> float:
        excess = returns - risk_free
        std = np.std(excess, ddof=1) if len(excess) > 1 else 1e-12
        if std < 1e-12:
            return 0.0
        return float(np.mean(excess) / std * np.sqrt(252))

    @staticmethod
    def _sortino(returns: np.ndarray, risk_free: float = 0.0) -> float:
        excess = returns - risk_free
        downside = excess[excess < 0]
        dd_std = np.std(downside, ddof=1) if len(downside) > 1 else 1e-12
        if dd_std < 1e-12:
            return 0.0
        return float(np.mean(excess) / dd_std * np.sqrt(252))

    @staticmethod
    def _max_drawdown(equity: np.ndarray) -> float:
        running_max = np.maximum.accumulate(equity)
        dd = (running_max - equity) / running_max
        return float(np.max(dd)) if len(dd) > 0 else 0.0

    @staticmethod
    def _risk_of_ruin(
        winrate: float, avg_win: float, avg_loss: float
    ) -> float:
        """Simplified risk-of-ruin estimate using the classic formula."""
        if avg_loss <= 0 or winrate <= 0 or winrate >= 1:
            return 1.0
        edge = winrate * avg_win - (1 - winrate) * avg_loss
        if edge <= 0:
            return 1.0
        ratio = avg_loss / avg_win if avg_win > 0 else 1.0
        q = 1 - winrate
        p = winrate
        if p == q:
            return 1.0
        return min(1.0, max(0.0, (q / p) ** (1.0 / ratio)))

    @staticmethod
    def _empty_metrics() -> Dict[str, float]:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "winrate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown": 0.0,
            "total_pnl": 0.0,
            "risk_of_ruin": 1.0,
        }

    # ── reporting ────────────────────────────────────────────────────
    @staticmethod
    def print_metrics(title: str, metrics: Dict[str, float]) -> None:
        print(f"\n{'=' * 55}")
        print(f"  {title}")
        print(f"{'=' * 55}")
        for k, v in metrics.items():
            print(f"  {k:<28s} : {v}")
        print(f"{'=' * 55}\n")

    @staticmethod
    def save_trade_log(trades: List[dict], path: str) -> None:
        df = pd.DataFrame(trades)
        df.to_csv(path, index=False)
        logger.info("Trade log saved → %s (%d trades)", path, len(df))
