from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional
import time


@dataclass
class BrokerRiskLimits:
    max_order_qty: int = 50
    max_notional_per_order: float = 100_000.0
    max_orders_per_second: int = 8  # Strictly below Zerodha/exchange 10 OPS cap
    max_daily_loss: float = 5_000.0


@dataclass
class OrderIntent:
    tradingsymbol: str
    exchange: str          # e.g., "NSE"
    transaction_type: str  # "BUY" or "SELL"
    quantity: int
    price: float
    product: str = "CNC"   # "CNC" for delivery, "MIS" for intraday
    order_type: str = "LIMIT"
    algo_id: Optional[str] = None


class KiteExecutionGateway:
    """Safe execution wrapper for Zerodha Kite Connect with pre-trade risk & paper mode."""

    def __init__(
        self,
        api_key: str,
        access_token: Optional[str] = None,
        limits: BrokerRiskLimits = BrokerRiskLimits(),
        live: bool = False,
        client: Optional[object] = None,
    ):
        self.api_key = api_key
        self.limits = limits
        self.live = live
        self.kill_switch = False
        self.realized_pnl = 0.0
        self._order_timestamps: List[float] = []
        self.audit_log: List[dict] = []

        if client is not None:
            self.kite = client
        elif live:
            from kiteconnect import KiteConnect
            self.kite = KiteConnect(api_key=api_key)
            if access_token:
                self.kite.set_access_token(access_token)
        else:
            self.kite = None

    def _check_risk(self, intent: OrderIntent) -> Optional[str]:
        if self.kill_switch:
            return "KILL_SWITCH_ACTIVE"
        if self.realized_pnl <= -abs(self.limits.max_daily_loss):
            self.kill_switch = True
            return "MAX_DAILY_LOSS_BREACHED"
        if intent.quantity <= 0 or intent.quantity > self.limits.max_order_qty:
            return "INVALID_OR_FAT_FINGER_QTY"
        if intent.quantity * intent.price > self.limits.max_notional_per_order:
            return "MAX_NOTIONAL_EXCEEDED"

        now = time.monotonic()
        self._order_timestamps = [t for t in self._order_timestamps if now - t < 1.0]
        if len(self._order_timestamps) >= self.limits.max_orders_per_second:
            return "OPS_RATE_LIMIT_EXCEEDED"
        self._order_timestamps.append(now)
        return None

    def submit_order(self, intent: OrderIntent) -> dict:
        reject = self._check_risk(intent)
        if reject is not None:
            record = {"status": "REJECTED", "reason": reject, "symbol": intent.tradingsymbol}
            self.audit_log.append(record)
            return record

        if not self.live:
            order_id = f"PAPER-{len(self.audit_log) + 1}"
            record = {
                "status": "PAPER_FILLED",
                "order_id": order_id,
                "symbol": intent.tradingsymbol,
                "side": intent.transaction_type,
                "qty": intent.quantity,
                "price": intent.price,
            }
            self.audit_log.append(record)
            return record

        params: Dict[str, object] = {
            "variety": "regular",
            "exchange": intent.exchange,
            "tradingsymbol": intent.tradingsymbol,
            "transaction_type": intent.transaction_type,
            "quantity": intent.quantity,
            "product": intent.product,
            "order_type": intent.order_type,
            "price": intent.price,
            "validity": "DAY",
        }
        if intent.algo_id:
            params["algo_id"] = intent.algo_id

        order_id = self.kite.place_order(**params)
        record = {
            "status": "LIVE_SUBMITTED",
            "order_id": str(order_id),
            "symbol": intent.tradingsymbol,
            "side": intent.transaction_type,
            "qty": intent.quantity,
            "price": intent.price,
        }
        self.audit_log.append(record)
        return record
