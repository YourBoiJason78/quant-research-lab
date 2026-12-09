from __future__ import annotations
import numpy as np
from live_broker.kite_runner import BrokerRiskLimits, KiteExecutionGateway, OrderIntent
from worldquant.composite_it_alpha import backtest_with_rebalance_band, build_it_composite_signal
from worldquant.sector_alpha_miner import NIFTY_IT_TICKERS, fetch_sector_ohlcv


def run_walkforward_check(
    decay_days: int = 12,
    rebalance_band: float = 0.04,
    cost_bps: float = 10.0,
    train_frac: float = 0.65,
) -> dict:
    syms, data, fwd_ret = fetch_sector_ohlcv(NIFTY_IT_TICKERS, period="2y")
    sectors = np.zeros(len(syms), dtype=int)
    sig = build_it_composite_signal(data)

    split = int(sig.shape[0] * train_frac)
    is_stats = backtest_with_rebalance_band(
        sig[:split], fwd_ret[:split], sectors, decay_days=decay_days, rebalance_band=rebalance_band, cost_bps=cost_bps
    )
    oos_stats = backtest_with_rebalance_band(
        sig[split:], fwd_ret[split:], sectors, decay_days=decay_days, rebalance_band=rebalance_band, cost_bps=cost_bps
    )
    full_stats = backtest_with_rebalance_band(
        sig, fwd_ret, sectors, decay_days=decay_days, rebalance_band=rebalance_band, cost_bps=cost_bps
    )
    return {
        "symbols": syms,
        "last_close": data["close"][-1],
        "in_sample": is_stats,
        "out_of_sample": oos_stats,
        "latest_weights": full_stats["latest_weights"],
    }


def build_long_only_kite_orders(
    symbols: list[str],
    weights: np.ndarray,
    last_close: np.ndarray,
    total_capital: float = 25_000.0,
    top_n: int = 3,
) -> list[OrderIntent]:
    """Allocates capital proportionally across the top_n positive-weight IT names."""
    pos_idx = [i for i in np.argsort(-weights) if weights[i] > 0][:top_n]
    if not pos_idx:
        return []
    sub_w = weights[pos_idx]
    sub_w = sub_w / np.sum(sub_w)

    intents: list[OrderIntent] = []
    for idx, alloc in zip(pos_idx, sub_w):
        px = float(last_close[idx])
        qty = int((total_capital * float(alloc)) // max(px, 1.0))
        if qty > 0:
            intents.append(
                OrderIntent(
                    tradingsymbol=symbols[idx].replace(".NS", ""),
                    exchange="NSE",
                    transaction_type="BUY",
                    quantity=qty,
                    price=round(px * 1.001, 2),
                    product="CNC",
                    algo_id="IT_COMP_01",
                )
            )
    return intents


if __name__ == "__main__":
    res = run_walkforward_check(decay_days=12, rebalance_band=0.04, cost_bps=10.0)
    is_s = res["in_sample"]
    oos_s = res["out_of_sample"]
    print("=== Walk-Forward Validation (Fixed decay=12, band=0.04, 10 bps Cost) ===")
    print(f"In-Sample     (65%): Sharpe={is_s['sharpe']:6.3f} | Fitness={is_s['fitness']:6.3f} | TO={is_s['turnover']:.3f} | DD={is_s['max_dd']:.3f}")
    print(f"Out-of-Sample (35%): Sharpe={oos_s['sharpe']:6.3f} | Fitness={oos_s['fitness']:6.3f} | TO={oos_s['turnover']:.3f} | DD={oos_s['max_dd']:.3f}")

    orders = build_long_only_kite_orders(
        res["symbols"], res["latest_weights"], res["last_close"], total_capital=25_000.0, top_n=3
    )
    gw = KiteExecutionGateway(
        api_key="paper_key",
        limits=BrokerRiskLimits(max_order_qty=25, max_notional_per_order=15_000.0, max_orders_per_second=5),
        live=False,
    )
    print("\n=== Long-Only Cash Equity Paper Orders (₹25,000 Allocation) ===")
    for o in orders:
        print(" ", gw.submit_order(o))
