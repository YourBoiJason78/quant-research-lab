from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
from live_broker.kite_runner import BrokerRiskLimits, KiteExecutionGateway, OrderIntent
from worldquant.walkforward_and_orders import build_long_only_kite_orders, run_walkforward_check

PAPER_STATE_PATH = Path("live_broker/paper_holdings.json")


def load_current_holdings(gw: KiteExecutionGateway, universe: List[str]) -> Dict[str, int]:
    """Fetches current CNC + net day quantities for Nifty IT symbols."""
    holdings: Dict[str, int] = {sym: 0 for sym in universe}
    if not gw.live or gw.kite is None:
        if PAPER_STATE_PATH.exists():
            saved = json.loads(PAPER_STATE_PATH.read_text())
            for sym in universe:
                holdings[sym] = int(saved.get(sym, 0))
        return holdings

    for h in gw.kite.holdings():
        sym = h.get("tradingsymbol", "")
        if sym in holdings:
            holdings[sym] += int(h.get("quantity", 0)) + int(h.get("t1_quantity", 0))

    net_pos = gw.kite.positions().get("net", [])
    for p in net_pos:
        sym = p.get("tradingsymbol", "")
        if sym in holdings and p.get("product") == "CNC":
            holdings[sym] += int(p.get("quantity", 0))
    return holdings


def compute_rebalance_deltas(
    current_qty: Dict[str, int],
    target_intents: List[OrderIntent],
    last_prices: Dict[str, float],
    algo_id: str = "IT_COMP_01",
) -> List[OrderIntent]:
    """Generates SELL orders first (to release margin), followed by net BUY orders."""
    target_map: Dict[str, int] = {o.tradingsymbol: o.quantity for o in target_intents}
    sells: List[OrderIntent] = []
    buys: List[OrderIntent] = []

    all_syms = sorted(set(current_qty.keys()) | set(target_map.keys()))
    for sym in all_syms:
        cur = current_qty.get(sym, 0)
        tgt = target_map.get(sym, 0)
        delta = tgt - cur
        px = last_prices.get(sym, 0.0)
        if delta < 0 and px > 0:
            sells.append(
                OrderIntent(
                    tradingsymbol=sym,
                    exchange="NSE",
                    transaction_type="SELL",
                    quantity=abs(delta),
                    price=round(px * 0.999, 2),
                    product="CNC",
                    algo_id=algo_id,
                )
            )
        elif delta > 0 and px > 0:
            buys.append(
                OrderIntent(
                    tradingsymbol=sym,
                    exchange="NSE",
                    transaction_type="BUY",
                    quantity=delta,
                    price=round(px * 1.001, 2),
                    product="CNC",
                    algo_id=algo_id,
                )
            )
    return sells + buys


def run_daily_rebalance(total_capital: float = 25_000.0, live: bool = False) -> None:
    wf = run_walkforward_check(decay_days=12, rebalance_band=0.04, cost_bps=10.0)
    universe = [s.replace(".NS", "") for s in wf["symbols"]]
    last_prices = {
        s.replace(".NS", ""): float(px) for s, px in zip(wf["symbols"], wf["last_close"])
    }

    target_orders = build_long_only_kite_orders(
        wf["symbols"],
        wf["latest_weights"],
        wf["last_close"],
        total_capital=total_capital,
        top_n=3,
    )

    gw = KiteExecutionGateway(
        api_key="paper_key",
        limits=BrokerRiskLimits(
            max_order_qty=25,
            max_notional_per_order=15_000.0,
            max_orders_per_second=5,
        ),
        live=live,
    )

    current = load_current_holdings(gw, universe)
    deltas = compute_rebalance_deltas(current, target_orders, last_prices)

    print(f"Current Holdings: { {k: v for k, v in current.items() if v > 0} }")
    if not deltas:
        print("Portfolio already at target weights; zero rebalance orders needed.")
        return

    updated = dict(current)
    for order in deltas:
        resp = gw.submit_order(order)
        print(" ", resp)
        if not live and resp.get("status") == "PAPER_FILLED":
            sign = 1 if order.transaction_type == "BUY" else -1
            updated[order.tradingsymbol] = updated.get(order.tradingsymbol, 0) + sign * order.quantity

    if not live:
        PAPER_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        PAPER_STATE_PATH.write_text(json.dumps(updated, indent=2))


if __name__ == "__main__":
    run_daily_rebalance(total_capital=25_000.0, live=False)
