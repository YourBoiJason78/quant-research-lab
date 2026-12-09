from __future__ import annotations
from collections import deque
from typing import Dict, List
import math
import numpy as np
from prosperity.engine import Order, TradingState


class AvellanedaStoikovMM:
    """Inventory-skewed market maker for stationary/mean-reverting assets."""

    def __init__(self, symbol: str, limit: int = 50, gamma: float = 0.05, sigma: float = 1.5, kappa: float = 1.5):
        self.symbol = symbol
        self.limit = limit
        self.gamma = gamma
        self.sigma = sigma
        self.kappa = kappa

    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        depth = state.order_depths[self.symbol]
        if not depth.buy_orders or not depth.sell_orders:
            return {}

        best_bid = max(depth.buy_orders.keys())
        best_ask = min(depth.sell_orders.keys())
        mid = 0.5 * (best_bid + best_ask)
        q = state.position.get(self.symbol, 0)

        # Reservation price shifts against inventory; optimal half-spread scales with risk aversion
        reservation_px = mid - q * self.gamma * (self.sigma ** 2)
        half_spread = 0.5 * self.gamma * (self.sigma ** 2) + (1.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)

        bid_px = int(math.floor(reservation_px - half_spread))
        ask_px = int(math.ceil(reservation_px + half_spread))

        # Take liquidity if market crosses our reservation value, otherwise quote passively
        orders: List[Order] = []
        buy_cap = self.limit - q
        sell_cap = self.limit + q

        if best_ask < reservation_px and buy_cap > 0:
            take = min(buy_cap, -depth.sell_orders[best_ask])
            orders.append(Order(self.symbol, best_ask, take))
            buy_cap -= take
        if best_bid > reservation_px and sell_cap > 0:
            take = min(sell_cap, depth.buy_orders[best_bid])
            orders.append(Order(self.symbol, best_bid, -take))
            sell_cap -= take

        if buy_cap > 0:
            orders.append(Order(self.symbol, min(bid_px, best_bid + 1), min(15, buy_cap)))
        if sell_cap > 0:
            orders.append(Order(self.symbol, max(ask_px, best_ask - 1), -min(15, sell_cap)))

        return {self.symbol: orders}


class CointegratedPairsTrader:
    """Rolling z-score spread arbitrage between two cointegrated legs."""

    def __init__(self, leg_a: str, leg_b: str, hedge_ratio: float = 1.0, window: int = 40, entry_z: float = 2.0, exit_z: float = 0.4):
        self.leg_a = leg_a
        self.leg_b = leg_b
        self.hedge_ratio = hedge_ratio
        self.window = window
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.spread_hist: deque[float] = deque(maxlen=window)

    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        da = state.order_depths[self.leg_a]
        db = state.order_depths[self.leg_b]
        if not (da.buy_orders and da.sell_orders and db.buy_orders and db.sell_orders):
            return {}

        mid_a = 0.5 * (max(da.buy_orders) + min(da.sell_orders))
        mid_b = 0.5 * (max(db.buy_orders) + min(db.sell_orders))
        spread = mid_a - self.hedge_ratio * mid_b
        self.spread_hist.append(spread)

        if len(self.spread_hist) < self.window:
            return {}

        arr = np.asarray(self.spread_hist, dtype=np.float64)
        std = float(np.std(arr))
        if std < 1e-8:
            return {}

        z = (spread - float(np.mean(arr))) / std
        pos_a = state.position.get(self.leg_a, 0)
        target_a = pos_a

        if z > self.entry_z:
            target_a = -20
        elif z < -self.entry_z:
            target_a = 20
        elif abs(z) < self.exit_z:
            target_a = 0

        delta_a = target_a - pos_a
        if delta_a == 0:
            return {}

        orders_a = [Order(self.leg_a, min(da.sell_orders) if delta_a > 0 else max(da.buy_orders), delta_a)]
        delta_b = -int(round(delta_a * self.hedge_ratio))
        orders_b = [Order(self.leg_b, min(db.sell_orders) if delta_b > 0 else max(db.buy_orders), delta_b)] if delta_b != 0 else []
        return {self.leg_a: orders_a, self.leg_b: orders_b}
