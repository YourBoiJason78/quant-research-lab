from __future__ import annotations
import numpy as np


def cs_rank(x: np.ndarray) -> np.ndarray:
    """Cross-sectional rank mapped to [-0.5, 0.5] per timestamp (axis=1)."""
    order = np.argsort(x, axis=1)
    ranks = np.empty_like(order, dtype=np.float64)
    rows = np.arange(x.shape[0])[:, None]
    ranks[rows, order] = np.arange(x.shape[1], dtype=np.float64)
    return ranks / max(1, x.shape[1] - 1) - 0.5


def industry_neutralize(weights: np.ndarray, sectors: np.ndarray) -> np.ndarray:
    """Demean weights within each sector per day."""
    out = weights.copy()
    for sec in np.unique(sectors):
        mask = sectors == sec
        out[:, mask] -= np.mean(out[:, mask], axis=1, keepdims=True)
    return out


def linear_decay(weights: np.ndarray, window: int) -> np.ndarray:
    """Applies linear decay kernel [1, 2, ..., window] along time axis=0."""
    if window <= 1:
        return weights
    kernel = np.arange(1, window + 1, dtype=np.float64)
    kernel /= np.sum(kernel)
    out = np.zeros_like(weights)
    for t in range(weights.shape[0]):
        start = max(0, t - window + 1)
        k_slice = kernel[-(t - start + 1):]
        k_slice = k_slice / np.sum(k_slice)
        out[t] = np.sum(weights[start : t + 1] * k_slice[:, None], axis=0)
    return out


def backtest_cross_sectional_alpha(
    raw_signal: np.ndarray,
    forward_returns: np.ndarray,
    sectors: np.ndarray,
    decay_days: int = 5,
    cost_bps: float = 5.0,
) -> dict:
    """Simulates a dollar-neutral, industry-neutral cross-sectional alpha."""
    w = cs_rank(raw_signal)
    w = industry_neutralize(w, sectors)
    w = linear_decay(w, decay_days)

    # Normalize gross book size to 1.0 daily
    gross = np.sum(np.abs(w), axis=1, keepdims=True)
    w = np.divide(w, gross, out=np.zeros_like(w), where=gross > 1e-12)

    turnover = np.mean(np.sum(np.abs(np.diff(w, axis=0, prepend=0.0)), axis=1))
    tc = np.sum(np.abs(np.diff(w, axis=0, prepend=0.0)), axis=1) * (cost_bps * 1e-4)
    daily_pnl = np.sum(w * forward_returns, axis=1) - tc

    std = float(np.std(daily_pnl))
    sharpe = float(np.mean(daily_pnl) / std * np.sqrt(252.0)) if std > 1e-12 else 0.0
    cum_pnl = np.cumsum(daily_pnl)
    max_dd = float(np.max(np.maximum.accumulate(cum_pnl) - cum_pnl))

    return {
        "annualized_sharpe": sharpe,
        "daily_turnover": float(turnover),
        "total_return": float(cum_pnl[-1]),
        "max_drawdown": max_dd,
        "fitness": sharpe * np.sqrt(abs(float(np.mean(daily_pnl)) * 252.0) / max(float(turnover), 1e-4)),
    }
