"""
MacroDataFetcher – downloads and processes DXY, VIX, and COT data
for use as additional signal filters.

Data sources:
  - DXY (DX-Y.NYB) via yfinance
  - VIX (^VIX)     via yfinance
  - COT (Gold)     via CFTC public data
"""

import io
import logging
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.config import TradingConfig

logger = logging.getLogger(__name__)


class MacroDataFetcher:
    """Fetches and processes macro data: DXY, VIX, COT."""

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg

    # ── DXY ──────────────────────────────────────────────────────────
    def fetch_dxy(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Download DXY from yfinance."""
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError(
                "yfinance is not installed. Run: pip install yfinance"
            )

        logger.info("Fetching DXY data: %s to %s ...", start_date, end_date)
        df = yf.download(
            "DX-Y.NYB",
            start=start_date,
            end=end_date,
            interval="1d",
            progress=False,
        )

        if df.empty:
            logger.warning("No DXY data returned.")
            return pd.DataFrame()

        df = df.reset_index()
        # Handle multi-level columns from yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [
                c[0] if isinstance(c, tuple) else c for c in df.columns
            ]
        df.columns = [str(c).lower().strip() for c in df.columns]

        result = pd.DataFrame()
        date_col = "date" if "date" in df.columns else "datetime"
        result["datetime"] = pd.to_datetime(df[date_col])
        result["dxy_close"] = df["close"].values.astype(float)
        result["dxy_return_1d"] = result["dxy_close"].pct_change()
        result["dxy_sma20"] = (
            result["dxy_close"].rolling(20, min_periods=1).mean()
        )
        result = result.set_index("datetime")

        logger.info("DXY: %d rows fetched.", len(result))
        return result

    # ── VIX ──────────────────────────────────────────────────────────
    def fetch_vix(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Download VIX from yfinance."""
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError(
                "yfinance is not installed. Run: pip install yfinance"
            )

        logger.info("Fetching VIX data: %s to %s ...", start_date, end_date)
        df = yf.download(
            "^VIX",
            start=start_date,
            end=end_date,
            interval="1d",
            progress=False,
        )

        if df.empty:
            logger.warning("No VIX data returned.")
            return pd.DataFrame()

        df = df.reset_index()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [
                c[0] if isinstance(c, tuple) else c for c in df.columns
            ]
        df.columns = [str(c).lower().strip() for c in df.columns]

        result = pd.DataFrame()
        date_col = "date" if "date" in df.columns else "datetime"
        result["datetime"] = pd.to_datetime(df[date_col])
        result["vix_close"] = df["close"].values.astype(float)
        result["vix_sma20"] = (
            result["vix_close"].rolling(20, min_periods=1).mean()
        )

        low = self.cfg.vix_low_threshold
        high = self.cfg.vix_high_threshold
        result["vix_regime"] = result["vix_close"].apply(
            lambda x: "LOW" if x < low else ("HIGH" if x > high else "MED")
        )
        result = result.set_index("datetime")

        logger.info("VIX: %d rows fetched.", len(result))
        return result

    # ── COT (Gold) ───────────────────────────────────────────────────
    def fetch_cot_gold(
        self, start_date: str, end_date: str
    ) -> pd.DataFrame:
        """Download COT report from CFTC for Gold (COMEX)."""
        import requests

        logger.info("Fetching COT data for Gold...")

        # Try multiple CFTC URLs (format may change)
        urls = [
            "https://www.cftc.gov/dea/newcot/deacom.zip",
            "https://www.cftc.gov/dea/newcot/deacot.zip",
        ]

        resp = None
        for url in urls:
            try:
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()
                break
            except Exception as exc:
                logger.debug("COT URL %s failed: %s", url, exc)
                resp = None

        if resp is None:
            logger.warning("Failed to download COT data from all URLs.")
            return pd.DataFrame()

        try:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                csv_name = z.namelist()[0]
                with z.open(csv_name) as f:
                    cot_df = pd.read_csv(f)
        except Exception as exc:
            logger.error("Failed to parse COT zip: %s", exc)
            return pd.DataFrame()

        cot_df.columns = [c.strip().lower() for c in cot_df.columns]

        # Filter for Gold
        gold_mask = pd.Series(False, index=cot_df.index)
        for col in cot_df.columns:
            if "market" in col and "exchange" in col:
                gold_mask = cot_df[col].astype(str).str.contains(
                    "GOLD", case=False, na=False
                )
                break

        if gold_mask.sum() == 0 and "cftc_commodity_code" in cot_df.columns:
            gold_mask = (
                cot_df["cftc_commodity_code"]
                .astype(str)
                .str.contains("088691", na=False)
            )

        gold_df = cot_df[gold_mask].copy()
        if gold_df.empty:
            logger.warning("No Gold data found in COT report.")
            return pd.DataFrame()

        # Find date column
        date_col = None
        for col in gold_df.columns:
            if "date" in col:
                date_col = col
                break

        if date_col is None:
            logger.warning("No date column found in COT data.")
            return pd.DataFrame()

        result = pd.DataFrame()
        result["datetime"] = pd.to_datetime(gold_df[date_col].values)

        # Find position columns (naming varies by report year)
        nc_long = self._find_col(
            gold_df,
            [
                "noncommercial_positions-long_all",
                "noncomm_positions_long_all",
                "noncommercial long",
            ],
        )
        nc_short = self._find_col(
            gold_df,
            [
                "noncommercial_positions-short_all",
                "noncomm_positions_short_all",
                "noncommercial short",
            ],
        )
        comm_long = self._find_col(
            gold_df,
            [
                "commercial_positions-long_all",
                "comm_positions_long_all",
                "commercial long",
            ],
        )
        comm_short = self._find_col(
            gold_df,
            [
                "commercial_positions-short_all",
                "comm_positions_short_all",
                "commercial short",
            ],
        )

        if nc_long and nc_short:
            result["cot_net_noncommercial"] = (
                gold_df[nc_long].values.astype(float)
                - gold_df[nc_short].values.astype(float)
            )
        else:
            result["cot_net_noncommercial"] = 0

        if comm_long and comm_short:
            result["cot_net_commercial"] = (
                gold_df[comm_long].values.astype(float)
                - gold_df[comm_short].values.astype(float)
            )
        else:
            result["cot_net_commercial"] = 0

        result["cot_positioning_bias"] = np.where(
            result["cot_net_noncommercial"] > 0, 1, -1
        )

        result = result.set_index("datetime").sort_index()
        result = result[start_date:end_date]

        logger.info("COT Gold: %d weekly rows fetched.", len(result))
        return result

    # ── merging ──────────────────────────────────────────────────────
    def merge_with_ohlcv(
        self,
        df_ohlcv: pd.DataFrame,
        df_dxy: pd.DataFrame,
        df_vix: pd.DataFrame,
        df_cot: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Merge macro data into OHLCV with forward-fill (no lookahead).
        """
        merged = df_ohlcv.copy()
        for name, macro in [("DXY", df_dxy), ("VIX", df_vix), ("COT", df_cot)]:
            if macro.empty:
                logger.warning("No %s data to merge.", name)
                continue
            macro = macro[~macro.index.duplicated(keep="first")]
            merged = merged.join(macro, how="left")
            for col in macro.columns:
                if col in merged.columns:
                    merged[col] = merged[col].ffill()
            logger.info("Merged %s: %d columns.", name, len(macro.columns))

        return merged

    # ── convenience ──────────────────────────────────────────────────
    def fetch_and_save(self, df_ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Fetch all macro data, merge, and save macro columns to CSV."""
        start = str(df_ohlcv.index.min().date())
        end = str(df_ohlcv.index.max().date())

        df_dxy = self.fetch_dxy(start, end)
        df_vix = self.fetch_vix(start, end)
        df_cot = self.fetch_cot_gold(start, end)

        merged = self.merge_with_ohlcv(df_ohlcv, df_dxy, df_vix, df_cot)

        # Collect macro column names
        macro_cols = []
        for df_m in [df_dxy, df_vix, df_cot]:
            if not df_m.empty:
                macro_cols.extend(df_m.columns.tolist())

        if macro_cols:
            existing = [c for c in macro_cols if c in merged.columns]
            macro_df = merged[existing].copy()
            macro_df.index.name = "datetime"
            save_path = Path(self.cfg.macro_data_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            macro_df.to_csv(str(save_path))
            logger.info(
                "Macro data saved to %s (%d rows, %d columns)",
                save_path,
                len(macro_df),
                len(existing),
            )

        return merged

    # ── helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _find_col(
        df: pd.DataFrame, candidates: list
    ) -> Optional[str]:
        """Find first matching column from candidates (fuzzy)."""
        for candidate in candidates:
            norm = candidate.replace("-", "_").replace(" ", "_").lower()
            for col in df.columns:
                col_norm = col.replace("-", "_").replace(" ", "_").lower()
                if norm in col_norm or col_norm in norm:
                    return col
        return None
