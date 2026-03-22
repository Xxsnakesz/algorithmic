"""
FinetuneEngine – fine-tunes Amazon Chronos-2 on XAUUSD-specific data.

Requires: chronos-forecasting, transformers, datasets, accelerate.
The training loop uses the Chronos tokenizer to convert time series into
token sequences and fine-tunes the underlying T5 model via teacher forcing.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from config.config import TradingConfig

logger = logging.getLogger(__name__)


class FinetuneEngine:
    """Fine-tunes Chronos-2 with domain-specific XAUUSD data."""

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg

    # ── dataset preparation ──────────────────────────────────────────
    def prepare_dataset(self, close: np.ndarray):
        """
        Create a HuggingFace-compatible dataset from close prices.
        Sliding window: window_size = context_length, stride = 1.
        Returns a datasets.Dataset with 'context' and 'target' columns.
        """
        try:
            from datasets import Dataset
        except ImportError:
            raise ImportError(
                "datasets is not installed. Run: pip install datasets"
            )

        window = self.cfg.context_length
        horizon = self.cfg.forecast_horizon
        total_len = window + horizon

        if len(close) < total_len:
            raise ValueError(
                f"Not enough data: need {total_len} bars, got {len(close)}"
            )

        contexts = []
        targets = []
        for i in range(len(close) - total_len + 1):
            contexts.append(close[i : i + window].tolist())
            targets.append(close[i + window : i + total_len].tolist())

        dataset = Dataset.from_dict({"context": contexts, "target": targets})
        logger.info("Prepared dataset with %d samples.", len(dataset))
        return dataset

    # ── fine-tuning ──────────────────────────────────────────────────
    def finetune(
        self,
        df: pd.DataFrame,
        output_dir: str = "output/finetuned_chronos",
    ) -> str:
        """
        Fine-tune Chronos-2 on XAUUSD data.
        Returns the path to the saved fine-tuned model.
        """
        try:
            from chronos import ChronosPipeline
        except ImportError:
            raise ImportError(
                "chronos-forecasting is not installed. "
                "Run: pip install chronos-forecasting"
            )

        close = df["close"].values.astype(np.float32)
        window = self.cfg.context_length
        horizon = self.cfg.forecast_horizon

        # Train / validation split
        val_size = max(
            window + horizon,
            int(len(close) * self.cfg.finetune_val_ratio),
        )
        train_close = close[:-val_size]
        n_samples = len(train_close) - window - horizon + 1

        if n_samples <= 0:
            raise ValueError(
                f"Insufficient data for fine-tuning: {len(train_close)} bars "
                f"(need > {window + horizon})."
            )

        # Load pipeline
        logger.info(
            "Loading base model %s for fine-tuning...",
            self.cfg.chronos_model_id,
        )
        pipeline = ChronosPipeline.from_pretrained(
            self.cfg.chronos_model_id,
            device_map=self.cfg.device,
            torch_dtype=torch.float32,
        )

        model = pipeline.model
        device = next(model.parameters()).device
        model.train()

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.cfg.finetune_lr
        )

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # Build sliding-window pairs
        contexts = []
        targets = []
        for i in range(n_samples):
            contexts.append(train_close[i : i + window])
            targets.append(train_close[i + window : i + window + horizon])

        best_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.cfg.finetune_epochs):
            indices = np.random.permutation(n_samples)
            epoch_loss = 0.0
            n_batches = 0

            # Cap samples per epoch for speed
            samples_per_epoch = min(500, n_samples)
            batch_size = 8

            for start in range(0, samples_per_epoch, batch_size):
                batch_idx = indices[start : start + batch_size]
                ctx_batch = torch.tensor(
                    np.stack([contexts[i] for i in batch_idx]),
                    dtype=torch.float32,
                ).to(device)
                tgt_batch = torch.tensor(
                    np.stack([targets[i] for i in batch_idx]),
                    dtype=torch.float32,
                ).to(device)

                try:
                    # Use Chronos tokenizer for token-level training
                    tokenizer = getattr(pipeline, "tokenizer", None)
                    if tokenizer is not None and hasattr(
                        tokenizer, "context_input_transform"
                    ):
                        ctx_tokens = tokenizer.context_input_transform(ctx_batch)
                        tgt_tokens = tokenizer.context_input_transform(tgt_batch)

                        outputs = model(
                            input_ids=ctx_tokens["input_ids"].to(device),
                            attention_mask=ctx_tokens["attention_mask"].to(device),
                            labels=tgt_tokens["input_ids"].to(device),
                        )
                        loss = outputs.loss
                    else:
                        # Fallback: encode-decode with full sequence
                        full_seq = torch.cat([ctx_batch, tgt_batch], dim=1)
                        tok = getattr(pipeline, "tokenizer", None)
                        if tok is not None and hasattr(tok, "input_transform"):
                            tokens = tok.input_transform(full_seq)
                            input_ids = tokens["input_ids"][:, : window // 2].to(device)
                            labels = tokens["input_ids"][:, window // 2 :].to(device)
                            outputs = model(input_ids=input_ids, labels=labels)
                            loss = outputs.loss
                        else:
                            raise AttributeError("Chronos tokenizer API not found.")

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                    epoch_loss += loss.item()
                    n_batches += 1

                except Exception as exc:
                    logger.debug("Training step error: %s", exc)
                    continue

            avg_loss = epoch_loss / max(n_batches, 1)
            logger.info(
                "Epoch %d/%d – avg_loss: %.6f (%d batches)",
                epoch + 1,
                self.cfg.finetune_epochs,
                avg_loss,
                n_batches,
            )

            if n_batches == 0:
                logger.error(
                    "No successful training batches. "
                    "Chronos tokenizer API may be incompatible."
                )
                break

            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                try:
                    model.save_pretrained(str(out_path))
                    if hasattr(pipeline, "tokenizer") and hasattr(
                        pipeline.tokenizer, "save_pretrained"
                    ):
                        pipeline.tokenizer.save_pretrained(str(out_path))
                    if hasattr(pipeline, "config"):
                        pipeline.config.save_pretrained(str(out_path))
                except Exception:
                    torch.save(
                        model.state_dict(),
                        str(out_path / "pytorch_model.bin"),
                    )
            else:
                patience_counter += 1
                if patience_counter >= 1:
                    logger.info("Early stopping at epoch %d.", epoch + 1)
                    break

        logger.info("Fine-tuned model saved to %s", out_path)
        return str(out_path)

    # ── evaluation ───────────────────────────────────────────────────
    def evaluate(
        self,
        df: pd.DataFrame,
        model_path: str,
    ) -> Dict[str, float]:
        """Compare MAE between pre-trained and fine-tuned models."""
        try:
            from chronos import ChronosPipeline
        except ImportError:
            raise ImportError("chronos-forecasting is not installed.")

        close = df["close"].values.astype(np.float32)
        window = self.cfg.context_length
        horizon = self.cfg.forecast_horizon

        # Use last portion as test set
        test_size = min(100, len(df) // 5)
        n_eval = min(50, test_size - horizon)

        if n_eval <= 0:
            logger.warning("Not enough data for evaluation.")
            return {
                "pretrained_mae": 0.0,
                "finetuned_mae": 0.0,
                "improvement_pct": 0.0,
            }

        logger.info("Loading pre-trained model for comparison...")
        pretrained = ChronosPipeline.from_pretrained(
            self.cfg.chronos_model_id,
            device_map=self.cfg.device,
            torch_dtype=torch.float32,
        )
        logger.info("Loading fine-tuned model for comparison...")
        finetuned = ChronosPipeline.from_pretrained(
            model_path,
            device_map=self.cfg.device,
            torch_dtype=torch.float32,
        )

        pretrained_errors = []
        finetuned_errors = []

        start_idx = len(close) - test_size

        for i in range(n_eval):
            idx = start_idx + i
            if idx < window or idx + horizon > len(close):
                continue
            ctx = torch.tensor(
                close[idx - window : idx], dtype=torch.float32
            ).unsqueeze(0)
            actual = close[idx : idx + horizon]

            pt_fc = pretrained.predict(
                ctx, horizon, num_samples=self.cfg.num_samples
            )
            pt_mean = pt_fc.numpy()[0].mean(axis=0)

            ft_fc = finetuned.predict(
                ctx, horizon, num_samples=self.cfg.num_samples
            )
            ft_mean = ft_fc.numpy()[0].mean(axis=0)

            pretrained_errors.append(np.abs(pt_mean - actual).mean())
            finetuned_errors.append(np.abs(ft_mean - actual).mean())

        pt_mae = float(np.mean(pretrained_errors)) if pretrained_errors else 0.0
        ft_mae = float(np.mean(finetuned_errors)) if finetuned_errors else 0.0
        improvement = (
            ((pt_mae - ft_mae) / pt_mae * 100) if pt_mae > 0 else 0.0
        )

        result = {
            "pretrained_mae": round(pt_mae, 4),
            "finetuned_mae": round(ft_mae, 4),
            "improvement_pct": round(improvement, 2),
        }
        logger.info("Evaluation: %s", result)
        return result
