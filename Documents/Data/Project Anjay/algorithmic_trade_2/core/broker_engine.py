"""
OandaBrokerEngine – live order execution and position sync via OANDA v20 REST API.

Responsibilities
----------------
1. Fetch live OHLCV candles  (replaces CSV _fetch_latest_data)
2. Query real open positions  (no more memory-only state mismatch)
3. Place market orders with SL and TP attached
4. Close positions
5. Read real account equity

Requires config fields:
    oanda_api_key      : str   – OANDA API token
    oanda_account_id   : str   – OANDA account ID
    oanda_environment  : str   – "practice" | "live"

Install dependency:  pip install oandapyV20
OANDA docs: https://developer.oanda.com/rest-live-v20/introduction/
"""

import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from config.config import TradingConfig

logger = logging.getLogger(__name__)

# OANDA instrument for gold
_INSTRUMENT = "XAU_USD"

# Map our timeframe strings to OANDA granularity codes
_GRANULARITY_MAP = {
    "M1":  "M1",
    "M5":  "M5",
    "M15": "M15",
    "M30": "M30",
    "H1":  "H1",
    "H4":  "H4",
    "D1":  "D",
    "D":   "D",
    "W1":  "W",
}


class OandaBrokerEngine:
    """
    Thin wrapper around oandapyV20 for order execution and position sync.
    All public methods raise RuntimeError on API failure so ForwardEngine
    can catch and log without crashing the loop.
    """

    def __init__(self, cfg: TradingConfig) -> None:
        self.cfg = cfg
        self._client = None
        self._account_id = cfg.oanda_account_id
        self._instrument = _INSTRUMENT
        self._granularity = _GRANULARITY_MAP.get(cfg.timeframe.upper(), "H1")
        self._connect()

    # ── connection ───────────────────────────────────────────────────
    def _connect(self) -> None:
        try:
            import oandapyV20
            env = "practice" if self.cfg.oanda_environment == "practice" else "live"
            self._client = oandapyV20.API(
                access_token=self.cfg.oanda_api_key,
                environment=env,
            )
            logger.info("OANDA connected (%s environment)", env)
        except ImportError:
            raise ImportError(
                "oandapyV20 not installed. Run: pip install oandapyV20"
            )

    # ── candle data ──────────────────────────────────────────────────
    def fetch_candles(self, count: int = 600) -> Optional[pd.DataFrame]:
        """
        Fetch the last `count` completed candles from OANDA.
        Returns DataFrame with columns: open, high, low, close, volume
        indexed by datetime (UTC).
        """
        try:
            from oandapyV20.endpoints.instruments import InstrumentsCandles
            params = {
                "granularity": self._granularity,
                "count": count,
                "price": "M",  # midpoint prices
            }
            req = InstrumentsCandles(instrument=self._instrument, params=params)
            self._client.request(req)
            candles = req.response["candles"]

            rows = []
            for c in candles:
                if not c["complete"]:
                    continue  # skip incomplete (current) candle
                mid = c["mid"]
                rows.append({
                    "datetime": pd.Timestamp(c["time"]).tz_localize(None),
                    "open":     float(mid["o"]),
                    "high":     float(mid["h"]),
                    "low":      float(mid["l"]),
                    "close":    float(mid["c"]),
                    "volume":   int(c["volume"]),
                })

            if not rows:
                logger.warning("OANDA returned no completed candles.")
                return None

            df = pd.DataFrame(rows).set_index("datetime").sort_index()
            logger.debug("OANDA candles fetched: %d bars, last=%s", len(df), df.index[-1])
            return df

        except Exception as exc:
            raise RuntimeError(f"fetch_candles failed: {exc}") from exc

    # ── account equity ───────────────────────────────────────────────
    def get_equity(self) -> float:
        """Return current NAV (net asset value) of the account."""
        try:
            from oandapyV20.endpoints.accounts import AccountSummary
            req = AccountSummary(accountID=self._account_id)
            self._client.request(req)
            nav = float(req.response["account"]["NAV"])
            logger.debug("OANDA equity: %.2f", nav)
            return nav
        except Exception as exc:
            raise RuntimeError(f"get_equity failed: {exc}") from exc

    # ── open positions ────────────────────────────────────────────────
    def get_open_position(self) -> Optional[dict]:
        """
        Return the open XAU_USD position dict or None if no position.

        Returned dict keys:
            direction   : 1 (long) or -1 (short)
            units       : absolute units (float)
            avg_price   : float
            unrealized_pnl : float
            trade_id    : str  (OANDA trade ID for closing)
        """
        try:
            from oandapyV20.endpoints.positions import PositionDetails
            req = PositionDetails(
                accountID=self._account_id,
                instrument=self._instrument,
            )
            self._client.request(req)
            pos = req.response["position"]

            long_units  = int(pos["long"]["units"])
            short_units = int(pos["short"]["units"])  # negative

            if long_units > 0:
                return {
                    "direction":        1,
                    "units":            long_units,
                    "avg_price":        float(pos["long"]["averagePrice"]),
                    "unrealized_pnl":   float(pos["long"]["unrealizedPL"]),
                    "trade_id":         pos["long"].get("tradeIDs", [None])[0],
                }
            elif short_units < 0:
                return {
                    "direction":        -1,
                    "units":            abs(short_units),
                    "avg_price":        float(pos["short"]["averagePrice"]),
                    "unrealized_pnl":   float(pos["short"]["unrealizedPL"]),
                    "trade_id":         pos["short"].get("tradeIDs", [None])[0],
                }
            return None  # no open position

        except Exception as exc:
            # OANDA returns 404 when position doesn't exist — treat as no position
            if "404" in str(exc) or "No position" in str(exc):
                return None
            raise RuntimeError(f"get_open_position failed: {exc}") from exc

    # ── place order ───────────────────────────────────────────────────
    def place_order(
        self,
        direction: int,   # 1=long, -1=short
        units: float,
        sl: float,
        tp1: float,
    ) -> str:
        """
        Place a market order with stop-loss and take-profit.
        Returns the OANDA trade ID string.

        Note: units must be positive integer.
        OANDA uses positive = buy, negative = sell.
        """
        try:
            from oandapyV20.endpoints.orders import OrderCreate

            signed_units = int(units) if direction == 1 else -int(units)

            order_data = {
                "order": {
                    "type":        "MARKET",
                    "instrument":  self._instrument,
                    "units":       str(signed_units),
                    "timeInForce": "FOK",   # Fill Or Kill
                    "stopLossOnFill": {
                        "price": f"{sl:.2f}",
                        "timeInForce": "GTC",
                    },
                    "takeProfitOnFill": {
                        "price": f"{tp1:.2f}",
                        "timeInForce": "GTC",
                    },
                }
            }

            req = OrderCreate(accountID=self._account_id, data=order_data)
            self._client.request(req)

            trade_id = (
                req.response
                .get("orderFillTransaction", {})
                .get("tradeOpened", {})
                .get("tradeID", "unknown")
            )
            logger.info(
                "OANDA order placed: %s units=%d SL=%.2f TP=%.2f → trade_id=%s",
                "LONG" if direction == 1 else "SHORT",
                abs(signed_units),
                sl,
                tp1,
                trade_id,
            )
            return trade_id

        except Exception as exc:
            raise RuntimeError(f"place_order failed: {exc}") from exc

    # ── close position ────────────────────────────────────────────────
    def close_position(self) -> float:
        """
        Close the entire XAU_USD position.
        Returns realised PnL of the close transaction.
        """
        try:
            from oandapyV20.endpoints.positions import PositionClose
            data = {"longUnits": "ALL", "shortUnits": "ALL"}
            req = PositionClose(
                accountID=self._account_id,
                instrument=self._instrument,
                data=data,
            )
            self._client.request(req)

            pnl = 0.0
            for key in ("longOrderFillTransaction", "shortOrderFillTransaction"):
                txn = req.response.get(key, {})
                if txn:
                    pnl += float(txn.get("pl", 0.0))

            logger.info("OANDA position closed, PnL=%.2f", pnl)
            return pnl

        except Exception as exc:
            raise RuntimeError(f"close_position failed: {exc}") from exc

    # ── update SL on existing trade ───────────────────────────────────
    def update_sl(self, trade_id: str, new_sl: float) -> None:
        """Move stop-loss on an open trade (for trailing stop)."""
        try:
            from oandapyV20.endpoints.trades import TradeCRCDO
            data = {
                "stopLoss": {
                    "price": f"{new_sl:.2f}",
                    "timeInForce": "GTC",
                }
            }
            req = TradeCRCDO(
                accountID=self._account_id,
                tradeID=trade_id,
                data=data,
            )
            self._client.request(req)
            logger.debug("OANDA SL updated: trade_id=%s new_sl=%.2f", trade_id, new_sl)
        except Exception as exc:
            raise RuntimeError(f"update_sl failed: {exc}") from exc
