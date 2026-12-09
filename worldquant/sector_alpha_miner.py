from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import yfinance as yf
from worldquant.alphas import ALPHA_LIBRARY, ts_mean, ts_zscore
from worldquant.alpha_sim import backtest_cross_sectional_alpha

NIFTY_IT_TICKERS: List[str] = [
    "INFY.NS",
    "TCS.NS",
    "HCLTECH.NS",
    "TECHM.NS",
    "WIPRO.NS",
    "LTIM.NS",
    "PERSISTENT.NS",
    "COFORGE.NS",
    "MPHASIS.NS",
    "OFSS.NS",
]


def fetch_sector_ohlcv(
    tickers: List[str] = NIFTY_IT_TICKERS,
    period: str = "2y",
) -> Tuple[List[str], Dict[str, np.ndarray], np.ndarray]:
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    valid_syms: List[str] = []
    for sym in tickers:
        if sym in raw["Close"].columns and raw["Close"][sym].dropna().shape[0] > 200:
            valid_syms.append(sym)

    close_df = raw["Close"][valid_syms].ffill().dropna()
    idx = close_df.index
    open_df = raw["Open"][valid_syms].reindex(idx).ffill()
    high_df = raw["High"][valid_syms].reindex(idx).ffill()
    low_df = raw["Low"][valid_syms].reindex(idx).ffill()
    vol_df = raw["Volume"][valid_syms].reindex(idx).fillna(0.0)

    close = close_df.to_numpy(dtype=np.float64)
    open_px = open_df.to_numpy(dtype=np.float64)
    high = high_df.to_numpy(dtype=np.float64)
    low = low_df.to_numpy(dtype=np.float64)
    volume = vol_df.to_numpy(dtype=np.float64)
    vwap = (high + low + close) / 3.0

    # Delay=1 forward open-to-open or close-to-close return
    ret = np.zeros_like(close)
    ret[1:] = (close[1:] - close[:-1]) / np.maximum(close[:-1], 1e-8)
    fwd_ret = np.zeros_like(ret)
    fwd_ret[:-1] = ret[1:]

    data = {
        "open": open_px,
        "high": high,
        "low": low,
        "close": close,
        "vwap": vwap,
        "volume": volume,
    }
    return valid_syms, data, fwd_ret


def alpha_sector_residual_reversion(data: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Captures stock-specific overshoot relative to the equal-weighted IT sector return,
    damped by abnormal volume spikes.
    BRAIN Fast Expression:
      -group_neutralize(ts_delta(close, 3) / delay(close, 3), subindustry)
    """
    close = data["close"]
    ret3 = np.zeros_like(close)
    ret3[3:] = (close[3:] - close[:-3]) / np.maximum(close[:-3], 1e-8)
    sector_ret3 = np.mean(ret3, axis=1, keepdims=True)
    idio_ret3 = ret3 - sector_ret3
    vol_z = np.clip(ts_zscore(data["volume"], 15), -2.0, 2.0)
    return -idio_ret3 * (1.0 + 0.25 * vol_z)


def mine_nifty_it_alphas(period: str = "2y", cost_bps: float = 10.0) -> pd.DataFrame:
    syms, data, fwd_ret = fetch_sector_ohlcv(NIFTY_IT_TICKERS, period=period)
    sectors = np.zeros(len(syms), dtype=int)  # Single-industry dollar-neutral book

    candidates = [
        (spec.name, spec.fast_expression, spec.fn) for spec in ALPHA_LIBRARY
    ] + [
        (
            "IT_Residual_Rev_3D",
            "-group_neutralize(ts_delta(close, 3) / delay(close, 3), subindustry)",
            alpha_sector_residual_reversion,
        )
    ]

    rows = []
    for name, expr, fn in candidates:
        sig = fn(data)
        for decay in (1, 3, 5, 8):
            stats = backtest_cross_sectional_alpha(
                raw_signal=sig,
                forward_returns=fwd_ret,
                sectors=sectors,
                decay_days=decay,
                cost_bps=cost_bps,
            )
            rows.append({
                "alpha": name,
                "decay": decay,
                "sharpe": round(stats["annualized_sharpe"], 3),
                "fitness": round(stats["fitness"], 3),
                "turnover": round(stats["daily_turnover"], 3),
                "total_ret": round(stats["total_return"], 3),
                "max_dd": round(stats["max_drawdown"], 3),
                "brain_expr": expr,
            })

    df = pd.DataFrame(rows).sort_values(by=["fitness", "sharpe"], ascending=False)
    return df


if __name__ == "__main__":
    results = mine_nifty_it_alphas(period="2y", cost_bps=10.0)
    print("\n=== Nifty IT Intra-Sector Alpha Leaderboard (2Y Daily, 10 bps Cost) ===")
    print(results.to_string(index=False))
