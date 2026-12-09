from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Protocol
import numpy as np


@dataclass
class Order:
    symbol: str
    price: int
    quantity: int  # + for buy, - for sell


@dataclass
class OrderDepth:
    buy_orders: Dict[int, int] = field(default_factory=dict)   # price -> +qty
    sell_orders: Dict[int, int] = field(default_factory=dict)  # price -> -qty


@dataclass
class TradingState:
    timestamp: int
    order_depths: Dict[str, OrderDepth]
    position: Dict[str, int]


class TraderProtocol(Protocol):
    def run(self, state: TradingState) -> Dict[str, List[Order]]: ...


class ProsperityBacktester:
    def __init__(self, position_limits: Dict[str, int], passive_fill_prob: float = 0.35, seed: int = 42):
        self.position_limits = position_limits
        self.passive_fill_prob = passive_fill_prob
        self.rng = np.random.default_rng(seed)

    def run(self, trader: TraderProtocol, market_steps: List[Dict[str, OrderDepth]]) -> dict:
        positions: Dict[str, int] = {sym: 0 for sym in self.position_limits}
        cash: float = 0.0
        equity_curve: List[float] = []

        for t, depths in enumerate(market_steps):
            snap = {
                s: OrderDepth(dict(d.buy_orders), dict(d.sell_orders))
                for s, d in depths.items()
            }
            state = TradingState(timestamp=t * 100, order_depths=snap, position=dict(positions))
            orders_by_sym = trader.run(state)

            for sym, orders in orders_by_sym.items():
                limit = self.position_limits[sym]
                depth = depths[sym]
                asks = sorted(depth.sell_orders.items())
                bids = sorted(depth.buy_orders.items(), reverse=True)
                best_bid = bids[0][0] if bids else None
                best_ask = asks[0][0] if asks else None

                for order in orders:
                    qty = order.quantity
                    if qty > 0:
                        rem = min(qty, max(0, limit - positions[sym]))
                        # 1. Aggressive cross against resting asks
                        for ask_px, ask_vol in asks:
                            if rem <= 0 or ask_px > order.price:
                                break
                            fill = min(rem, -ask_vol)
                            positions[sym] += fill
                            cash -= fill * ask_px
                            rem -= fill
                        # 2. Passive fill if resting inside spread (order.price > best_bid)
                        if rem > 0 and best_bid is not None and order.price > best_bid:
                            if self.rng.random() < self.passive_fill_prob:
                                fill = min(rem, 5)
                                positions[sym] += fill
                                cash -= fill * order.price
                    elif qty < 0:
                        rem = min(-qty, max(0, limit + positions[sym]))
                        # 1. Aggressive cross against resting bids
                        for bid_px, bid_vol in bids:
                            if rem <= 0 or bid_px < order.price:
                                break
                            fill = min(rem, bid_vol)
                            positions[sym] -= fill
                            cash += fill * bid_px
                            rem -= fill
                        # 2. Passive fill if resting inside spread (order.price < best_ask)
                        if rem > 0 and best_ask is not None and order.price < best_ask:
                            if self.rng.random() < self.passive_fill_prob:
                                fill = min(rem, 5)
                                positions[sym] -= fill
                                cash += fill * order.price

            mtm = cash
            for sym, pos in positions.items():
                d = depths[sym]
                if d.buy_orders and d.sell_orders:
                    mid = 0.5 * (max(d.buy_orders.keys()) + min(d.sell_orders.keys()))
                    mtm += pos * mid
            equity_curve.append(mtm)

        eq = np.asarray(equity_curve, dtype=np.float64)
        returns = np.diff(eq, prepend=0.0)
        std = float(np.std(returns))
        sharpe = float(np.mean(returns) / std * np.sqrt(len(returns))) if std > 1e-12 else 0.0
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.max(peak - eq)) if len(eq) > 0 else 0.0

        return {
            "final_pnl": float(eq[-1]) if len(eq) > 0 else 0.0,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "final_positions": positions,
        }
