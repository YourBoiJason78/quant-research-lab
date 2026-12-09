from __future__ import annotations
import numpy as np
from worldquant.alpha_sim import cs_rank, industry_neutralize, linear_decay
from worldquant.sector_alpha_miner import (
    NIFTY_IT_TICKERS,
    alpha_intraday_clv_breakout,
    alpha_overnight_gap_momentum,
    alpha_vwap_trend,
    fetch_sector_ohlcv,
)


def build_it_composite_signal(data: dict[str, np.ndarray]) -> np.ndarray:
    """
    Combines persistent overnight gap momentum with short-term intraday close/VWAP reversion:
      rank(ts_sum((open - delay(close, 1)) / delay(close, 1), 10))
      - 0.7 * rank((close - vwap) / (high - low + 1e-6))
      - 0.5 * rank(CLV * rel_vol)
    """
    gap = cs_rank(alpha_overnight_gap_momentum(data))
    vwap_rev = -cs_rank(alpha_vwap_trend(data))
    clv_rev = -cs_rank(alpha_intraday_clv_breakout(data))
    return gap + 0.7 * vwap_rev + 0.5 * clv_rev


def backtest_with_rebalance_band(
    raw_signal: np.ndarray,
    forward_returns: np.ndarray,
    sectors: np.ndarray,
    decay_days: int = 10,
    rebalance_band: float = 0.03,
    cost_bps: float = 10.0,
) -> dict:
    """Suppresses trades smaller than `rebalance_band` to cut turnover drag."""
    w = cs_rank(raw_signal)
    w = industry_neutralize(w, sectors)
    w = linear_decay(w, decay_days)

    gross = np.sum(np.abs(w), axis=1, keepdims=True)
    target_w = np.divide(w, gross, out=np.zeros_like(w), where=gross > 1e-12)

    exec_w = np.zeros_like(target_w)
    cur = np.zeros(target_w.shape[1], dtype=np.float64)
    for t in range(target_w.shape[0]):
        diff = target_w[t] - cur
        trade_mask = np.abs(diff) >= rebalance_band
        cur = np.where(trade_mask, target_w[t], cur)
        g = np.sum(np.abs(cur))
        exec_w[t] = cur / g if g > 1e-12 else 0.0

    turnover = np.mean(np.sum(np.abs(np.diff(exec_w, axis=0, prepend=0.0)), axis=1))
    tc = np.sum(np.abs(np.diff(exec_w, axis=0, prepend=0.0)), axis=1) * (cost_bps * 1e-4)
    daily_pnl = np.sum(exec_w * forward_returns, axis=1) - tc

    std = float(np.std(daily_pnl))
    sharpe = float(np.mean(daily_pnl) / std * np.sqrt(252.0)) if std > 1e-12 else 0.0
    cum_pnl = np.cumsum(daily_pnl)
    max_dd = float(np.max(np.maximum.accumulate(cum_pnl) - cum_pnl))
    ann_ret = float(np.mean(daily_pnl)) * 252.0
    fitness = sharpe * np.sqrt(abs(ann_ret) / max(float(turnover), 1e-4))

    return {
        "sharpe": round(sharpe, 3),
        "fitness": round(fitness, 3),
        "turnover": round(float(turnover), 3),
        "ann_ret": round(ann_ret, 3),
        "max_dd": round(max_dd, 3),
        "latest_weights": exec_w[-1],
    }


if __name__ == "__main__":
    syms, data, fwd_ret = fetch_sector_ohlcv(NIFTY_IT_TICKERS, period="2y")
    sectors = np.zeros(len(syms), dtype=int)
    sig = build_it_composite_signal(data)

    print("=== Composite Nifty IT Alpha Sweep (10 bps Cost) ===")
    best = None
    for decay in (5, 8, 10, 15):
        for band in (0.0, 0.02, 0.04, 0.06):
            res = backtest_with_rebalance_band(sig, fwd_ret, sectors, decay_days=decay, rebalance_band=band, cost_bps=10.0)
            print(f"decay={decay:2d} | band={band:.2f} | sharpe={res['sharpe']:6.3f} | fitness={res['fitness']:6.3f} | to={res['turnover']:.3f} | ret={res['ann_ret']:6.3f} | dd={res['max_dd']:.3f}")
            if best is None or res["fitness"] > best[2]["fitness"]:
                best = (decay, band, res)

    d_best, b_best, r_best = best
    print(f"\nBest Config -> decay={d_best}, band={b_best} | Sharpe={r_best['sharpe']}, Fitness={r_best['fitness']}")
    print("Latest Target Portfolio Weights:")
    for sym, w_val, px in sorted(zip(syms, r_best["latest_weights"], data["close"][-1]), key=lambda x: -x[1]):
        print(f"  {sym:<14} weight={w_val:+.3f}  last_close=₹{px:,.2f}")
