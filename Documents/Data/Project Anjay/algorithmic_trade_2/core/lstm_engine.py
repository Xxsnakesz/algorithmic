"""
LSTMForecaster – LSTM-based directional classifier using PyTorch.
Classifies the next-12-bar direction as LONG / SHORT / FLAT from an
8-feature sequence of the last 64 bars.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config.config import TradingConfig

logger = logging.getLogger(__name__)


# ── network definition ───────────────────────────────────────────────
class LSTMNet(nn.Module):
    """2-layer LSTM with FC classification head."""

    def __init__(
        self,
        input_size: int = 8,
        hidden_size: int = 128,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            dropout=0.2,
            batch_first=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # last timestep
        return self.fc(out)


# ── forecaster class ─────────────────────────────────────────────────
class LSTMForecaster:
    """LSTM-based directional classifier for XAUUSD."""

    SEQUENCE_LENGTH = 64
    FEATURE_COLS = [
        "close", "ema_fast", "ema_slow", "atr", "adx",
        "return_1", "hl_spread", "candle_body",
    ]

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg
        self._model: Optional[LSTMNet] = None
        self._scaler: Optional[dict] = None  # {"mean": [...], "std": [...]}

    # ── feature helpers ──────────────────────────────────────────────
    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features needed for LSTM."""
        df = df.copy()
        df["return_1"] = df["close"].pct_change(1)
        df["hl_spread"] = (df["high"] - df["low"]) / df["close"]
        df["candle_body"] = (
            abs(df["close"] - df["open"]) / (df["high"] - df["low"] + 1e-9)
        )
        if "adx" not in df.columns:
            df["adx"] = 0.0
        return df

    def _prepare_labels(self, df: pd.DataFrame) -> pd.Series:
        """0=LONG, 1=SHORT, 2=FLAT (for CrossEntropyLoss)."""
        future_close = df["close"].shift(-self.cfg.forecast_horizon)
        diff = future_close - df["close"]
        threshold = df["atr"] * 0.3
        labels = pd.Series(2, index=df.index, dtype=int)  # default FLAT
        labels[diff > threshold] = 0   # LONG
        labels[diff < -threshold] = 1  # SHORT
        return labels

    @staticmethod
    def _compute_scaler(data: np.ndarray) -> dict:
        """Compute mean/std for normalization."""
        mean = data.mean(axis=0).tolist()
        std = data.std(axis=0).tolist()
        std = [s if s > 1e-9 else 1.0 for s in std]
        return {"mean": mean, "std": std}

    @staticmethod
    def _normalize(data: np.ndarray, scaler: dict) -> np.ndarray:
        mean = np.array(scaler["mean"])
        std = np.array(scaler["std"])
        return (data - mean) / std

    # ── training ─────────────────────────────────────────────────────
    def train(self, df: pd.DataFrame) -> None:
        """Train LSTM classifier on feature-enriched DataFrame."""
        df = self._prepare_features(df)
        labels = self._prepare_labels(df)

        feat_df = df[self.FEATURE_COLS].copy()
        feat_df["label"] = labels

        # Drop NaN and last forecast_horizon rows (no valid label)
        feat_df = feat_df.dropna()
        if len(feat_df) > self.cfg.forecast_horizon:
            feat_df = feat_df.iloc[: -self.cfg.forecast_horizon]

        values = feat_df[self.FEATURE_COLS].values.astype(np.float32)
        labels_arr = feat_df["label"].values.astype(np.int64)

        # Compute and apply scaler
        self._scaler = self._compute_scaler(values)
        values_norm = self._normalize(values, self._scaler)

        # Create sequences
        seq_len = self.SEQUENCE_LENGTH
        X_seqs, y_seqs = [], []
        for i in range(seq_len, len(values_norm)):
            X_seqs.append(values_norm[i - seq_len : i])
            y_seqs.append(labels_arr[i])

        X = np.array(X_seqs, dtype=np.float32)
        y = np.array(y_seqs, dtype=np.int64)

        # Time-aware split 80/20
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        logger.info(
            "LSTM training: %d train, %d val sequences.", len(X_train), len(X_val)
        )

        device = torch.device(
            self.cfg.device if self.cfg.device != "cpu" else "cpu"
        )
        self._model = LSTMNet(
            input_size=len(self.FEATURE_COLS),
            hidden_size=128,
            num_classes=3,
        ).to(device)

        optimizer = torch.optim.Adam(
            self._model.parameters(), lr=1e-3, weight_decay=1e-5
        )
        criterion = nn.CrossEntropyLoss()

        X_train_t = torch.tensor(X_train).to(device)
        y_train_t = torch.tensor(y_train).to(device)
        X_val_t = torch.tensor(X_val).to(device)
        y_val_t = torch.tensor(y_val).to(device)

        best_val_loss = float("inf")
        patience = 10
        patience_counter = 0

        for epoch in range(50):
            self._model.train()
            batch_size = 64
            indices = torch.randperm(len(X_train_t))
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, len(X_train_t), batch_size):
                batch_idx = indices[start : start + batch_size]
                X_batch = X_train_t[batch_idx]
                y_batch = y_train_t[batch_idx]

                optimizer.zero_grad()
                output = self._model(X_batch)
                loss = criterion(output, y_batch)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            # Validation
            self._model.eval()
            with torch.no_grad():
                val_out = self._model(X_val_t)
                val_loss = criterion(val_out, y_val_t).item()

            avg_train = epoch_loss / max(n_batches, 1)
            if (epoch + 1) % 10 == 0:
                logger.info(
                    "LSTM Epoch %d/50 – train_loss: %.4f, val_loss: %.4f",
                    epoch + 1, avg_train, val_loss,
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                model_path = Path(self.cfg.ensemble_lstm_path)
                model_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self._model.state_dict(), str(model_path))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info("LSTM early stopping at epoch %d.", epoch + 1)
                    break

        # Save scaler
        scaler_path = Path(self.cfg.ensemble_lstm_scaler_path)
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(scaler_path), "w") as f:
            json.dump(self._scaler, f)

        logger.info(
            "LSTM model saved to %s, scaler to %s (trained on %d samples)",
            self.cfg.ensemble_lstm_path,
            self.cfg.ensemble_lstm_scaler_path,
            len(X_train),
        )

    # ── prediction ───────────────────────────────────────────────────
    def predict(self, df_context: pd.DataFrame) -> int:
        """Return +1 (LONG), -1 (SHORT), or 0 (FLAT)."""
        if self._model is None or self._scaler is None:
            raise RuntimeError(
                "LSTM model not loaded. Call load() or train() first."
            )

        df = self._prepare_features(df_context.tail(self.SEQUENCE_LENGTH + 5).copy())
        feat_df = df[self.FEATURE_COLS].dropna().tail(self.SEQUENCE_LENGTH)

        if len(feat_df) < self.SEQUENCE_LENGTH:
            return 0  # FLAT if not enough data

        values = feat_df.values.astype(np.float32)
        values_norm = self._normalize(values, self._scaler)

        device = next(self._model.parameters()).device
        X = torch.tensor(values_norm, dtype=torch.float32).unsqueeze(0).to(device)

        self._model.eval()
        with torch.no_grad():
            output = self._model(X)
            proba = torch.softmax(output, dim=1).cpu().numpy()[0]

        # class 0=LONG(+1), class 1=SHORT(-1), class 2=FLAT(0)
        max_class = int(np.argmax(proba))
        class_map = {0: 1, 1: -1, 2: 0}
        return class_map[max_class]

    # ── loading ──────────────────────────────────────────────────────
    def load(
        self,
        model_path: Optional[str] = None,
        scaler_path: Optional[str] = None,
    ) -> None:
        """Load pre-trained LSTM model and scaler from files."""
        mp = model_path or self.cfg.ensemble_lstm_path
        sp = scaler_path or self.cfg.ensemble_lstm_scaler_path

        if not Path(mp).exists():
            raise FileNotFoundError(f"LSTM model not found: {mp}")
        if not Path(sp).exists():
            raise FileNotFoundError(f"LSTM scaler not found: {sp}")

        with open(sp, "r") as f:
            self._scaler = json.load(f)

        device = torch.device(
            self.cfg.device if self.cfg.device != "cpu" else "cpu"
        )
        self._model = LSTMNet(
            input_size=len(self.FEATURE_COLS),
            hidden_size=128,
            num_classes=3,
        ).to(device)
        self._model.load_state_dict(
            torch.load(mp, map_location=device, weights_only=True)
        )
        self._model.eval()
        logger.info("LSTM model loaded from %s", mp)
