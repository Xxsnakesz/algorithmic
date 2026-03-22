"""
XGBoostForecaster – gradient-boosted tree model for directional prediction.
Uses technical features to classify next-12-bar direction as UP / DOWN / FLAT.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.config import TradingConfig

logger = logging.getLogger(__name__)


class XGBoostForecaster:
    """XGBoost-based directional classifier for XAUUSD."""

    FEATURE_COLS = [
        "close", "open", "high", "low", "volume",
        "ema_fast", "ema_slow", "atr", "atr_rolling_avg", "adx",
        "return_1", "return_5", "return_20",
        "hl_spread", "candle_body",
    ]

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg
        self._model = None

    # ── feature engineering ──────────────────────────────────────────
    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features needed for XGBoost."""
        df = df.copy()
        df["return_1"] = df["close"].pct_change(1)
        df["return_5"] = df["close"].pct_change(5)
        df["return_20"] = df["close"].pct_change(20)
        df["hl_spread"] = (df["high"] - df["low"]) / df["close"]
        df["candle_body"] = (
            abs(df["close"] - df["open"]) / (df["high"] - df["low"] + 1e-9)
        )
        if "adx" not in df.columns:
            df["adx"] = 0.0
        return df

    def _prepare_labels(self, df: pd.DataFrame) -> pd.Series:
        """Label: direction of close 12 bars ahead, with ATR threshold."""
        future_close = df["close"].shift(-self.cfg.forecast_horizon)
        diff = future_close - df["close"]
        threshold = df["atr"] * 0.3
        labels = pd.Series(0, index=df.index, dtype=int)
        labels[diff > threshold] = 1    # up
        labels[diff < -threshold] = -1  # down
        return labels

    # ── training ─────────────────────────────────────────────────────
    def train(self, df: pd.DataFrame) -> None:
        """Train XGBoost classifier on feature-enriched DataFrame."""
        try:
            from xgboost import XGBClassifier
        except ImportError:
            raise ImportError(
                "xgboost is not installed. Run: pip install xgboost"
            )

        df = self._prepare_features(df)
        labels = self._prepare_labels(df)

        # Valid rows: no NaN in features or labels, exclude last horizon bars
        valid_mask = df[self.FEATURE_COLS].notna().all(axis=1) & labels.notna()
        valid_mask.iloc[-self.cfg.forecast_horizon :] = False

        X = df.loc[valid_mask, self.FEATURE_COLS].values
        y = labels[valid_mask].values

        # Map labels for XGBoost: -1 → 0, 0 → 1, 1 → 2
        y_mapped = y + 1

        # Time-aware split 80/20
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y_mapped[:split_idx], y_mapped[split_idx:]

        logger.info(
            "XGBoost training: %d train, %d val samples.", len(X_train), len(X_val)
        )

        self._model = XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.02,
            subsample=0.8,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            early_stopping_rounds=50,
            verbosity=0,
        )

        self._model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        # Save model
        out_path = Path(self.cfg.ensemble_xgb_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._model.save_model(str(out_path))
        logger.info(
            "XGBoost model saved to %s (trained on %d samples)",
            out_path, len(X_train),
        )

    # ── prediction ───────────────────────────────────────────────────
    def predict(self, bar: pd.Series, df_context: pd.DataFrame) -> int:
        """Return +1 (LONG), -1 (SHORT), or 0 (FLAT)."""
        if self._model is None:
            raise RuntimeError(
                "XGBoost model not loaded. Call load() or train() first."
            )

        df_ctx = self._prepare_features(df_context.tail(25).copy())
        row = df_ctx.iloc[-1]

        features = []
        for col in self.FEATURE_COLS:
            val = row.get(col, 0.0)
            features.append(float(val) if pd.notna(val) else 0.0)

        X = np.array([features])
        proba = self._model.predict_proba(X)[0]  # [down, flat, up]

        max_class = int(np.argmax(proba))
        max_prob = proba[max_class]

        if max_prob < 0.55:
            return 0  # FLAT if not confident

        return max_class - 1  # 0→-1, 1→0, 2→+1

    # ── loading ──────────────────────────────────────────────────────
    def load(self, path: Optional[str] = None) -> None:
        """Load a pre-trained XGBoost model from file."""
        try:
            from xgboost import XGBClassifier
        except ImportError:
            raise ImportError(
                "xgboost is not installed. Run: pip install xgboost"
            )

        model_path = path or self.cfg.ensemble_xgb_path
        if not Path(model_path).exists():
            raise FileNotFoundError(f"XGBoost model not found: {model_path}")

        self._model = XGBClassifier()
        self._model.load_model(model_path)
        logger.info("XGBoost model loaded from %s", model_path)
