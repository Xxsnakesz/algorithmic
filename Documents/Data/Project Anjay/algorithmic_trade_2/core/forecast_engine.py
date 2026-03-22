"""
ForecastEngine – wraps Amazon Chronos-2 for probabilistic time-series
forecasting.  Generates multi-step ahead predictions with quantiles.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import pandas as pd

from config.config import TradingConfig

logger = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    """Container for a single forecast output."""
    mean: np.ndarray
    q_low: np.ndarray
    q_high: np.ndarray
    slope: float
    expected_range: float


class ForecastEngine:
    """Loads a pre-trained Chronos-2 model and produces rolling forecasts."""

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg
        self._pipeline = None

    # ── lazy load ────────────────────────────────────────────────────
    def _load_model(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from chronos import ChronosPipeline
        except ImportError:
            raise ImportError(
                "chronos-forecasting is not installed. "
                "Run: pip install chronos-forecasting"
            )
        # Use fine-tuned model if configured, otherwise pre-trained
        model_id = self.cfg.chronos_model_id
        if self.cfg.use_finetuned_model and self.cfg.finetuned_model_path:
            model_id = self.cfg.finetuned_model_path
            logger.info("Loading fine-tuned Chronos-2 from: %s on %s ...", model_id, self.cfg.device)
        else:
            logger.info("Loading Chronos-2 model: %s on %s ...", model_id, self.cfg.device)
        self._pipeline = ChronosPipeline.from_pretrained(
            model_id,
            device_map=self.cfg.device,
            torch_dtype=torch.float32,
        )
        logger.info("Chronos-2 model loaded.")

    # ── public API ───────────────────────────────────────────────────
    def predict(self, series: pd.Series) -> ForecastResult:
        """
        Generate a probabilistic forecast from *series* (close prices).
        Only uses the last `context_length` observations.
        Returns a ForecastResult with mean, quantiles, slope, and range.
        """
        self._load_model()

        context = series.values[-self.cfg.context_length:]
        context_tensor = torch.tensor(context, dtype=torch.float32).unsqueeze(0)

        forecast_tensor = self._pipeline.predict(
            context_tensor,
            self.cfg.forecast_horizon,
            num_samples=self.cfg.num_samples,
        )  # shape: (1, num_samples, horizon)

        samples = forecast_tensor.numpy()[0]  # (num_samples, horizon)

        mean_fc = np.mean(samples, axis=0)
        q_low = np.quantile(samples, self.cfg.quantile_low, axis=0)
        q_high = np.quantile(samples, self.cfg.quantile_high, axis=0)

        slope = self._compute_slope(mean_fc)
        expected_range = float(np.mean(q_high - q_low))

        return ForecastResult(
            mean=mean_fc,
            q_low=q_low,
            q_high=q_high,
            slope=slope,
            expected_range=expected_range,
        )

    # ── helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _compute_slope(mean_forecast: np.ndarray) -> float:
        """OLS slope of the mean forecast path."""
        x = np.arange(len(mean_forecast), dtype=np.float64)
        y = mean_forecast.astype(np.float64)
        n = len(x)
        slope = (n * np.dot(x, y) - x.sum() * y.sum()) / (
            n * np.dot(x, x) - x.sum() ** 2 + 1e-12
        )
        return float(slope)
