from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List
import numpy as np
from worldquant.alpha_sim import backtest_cross_sectional_alpha


def ts_delta(x: np.ndarray, d: int) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    if d < x.shape[0]:
        out[d:] = x[d:] - x[:-d]
    return out


def ts_mean(x: np.ndarray, d: int) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    csum = np.cumsum(x, axis=0)
    out[:d] = csum[:d] / np.arange(1, d + 1)[:, None]
    out[d:] = (csum[d:] - csum[:-d]) / float(d)
    return out


def ts_std(x: np.ndarray, d: int) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    for t in range(x.shape[0]):
        start = max(0, t - d + 1)
        if t - start >= 1:
            out[t] = np.std(x[start : t + 1], axis=0)
    return out


def ts_zscore(x: np.ndarray, d: int) -> np.ndarray:
    mu = ts_mean(x, d)
    sd = ts_std(x, d)
    return np.divide(x - mu, sd, out=np.zeros_like(x), where=sd > 1e-12)


@dataclass
class AlphaSpec:
    name: str
    fast_expression: str
    fn: Callable[[Dict[str, np.ndarray]], np.ndarray]


def alpha_short_term_reversal(data: Dict[str, np.ndarray]) -> np.ndarray:
    # BRAIN: -rank(ts_delta(close, 5) / delay(close, 5))
    close = data["close"]
    ret5 = np.zeros_like(close)
    ret5[5:] = (close[5:] - close[:-5]) / np.maximum(close[:-5], 1e-8)
    return -ret5


def alpha_vol_scaled_momentum(data: Dict[str, np.ndarray]) -> np.ndarray:
    # BRAIN: rank(ts_delta(close, 20) / (ts_std(returns, 20) + 1e-6))
    close = data["close"]
    ret1 = np.zeros_like(close)
    ret1[1:] = (close[1:] - close[:-1]) / np.maximum(close[:-1], 1e-8)
    mom20 = ts_delta(close, 20) / np.maximum(np.roll(close, 20, axis=0), 1e-8)
    mom20[:20] = 0.0
    vol20 = ts_std(ret1, 20)
    return np.divide(mom20, vol20, out=np.zeros_like(close), where=vol20 > 1e-8)


def alpha_vwap_reversion(data: Dict[str, np.ndarray]) -> np.ndarray:
    # BRAIN: -rank((close - vwap) / (high - low + 1e-6))
    spread = np.maximum(data["high"] - data["low"], 1e-6)
    return -(data["close"] - data["vwap"]) / spread


def alpha_volume_price_divergence(data: Dict[str, np.ndarray]) -> np.ndarray:
    # BRAIN: -rank(ts_zscore(close, 10) * ts_zscore(volume, 10))
    return -(ts_zscore(data["close"], 10) * ts_zscore(data["volume"], 10))


def alpha_intraday_clv_pressure(data: Dict[str, np.ndarray]) -> np.ndarray:
    # Close Location Value weighted by relative volume
    # BRAIN: -rank(((2 * close - high - low) / (high - low + 1e-6)) * (volume / ts_mean(volume, 20)))
    hl = np.maximum(data["high"] - data["low"], 1e-6)
    clv = (2.0 * data["close"] - data["high"] - data["low"]) / hl
    rel_vol = np.divide(data["volume"], ts_mean(data["volume"], 20), out=np.ones_like(clv), where=ts_mean(data["volume"], 20) > 1e-8)
    return -(clv * rel_vol)


def alpha_overnight_gap_fade(data: Dict[str, np.ndarray]) -> np.ndarray:
    # BRAIN: -rank((open - delay(close, 1)) / delay(close, 1))
    close = data["close"]
    gap = np.zeros_like(close)
    gap[1:] = (data["open"][1:] - close[:-1]) / np.maximum(close[:-1], 1e-8)
    return -gap


ALPHA_LIBRARY: List[AlphaSpec] = [
    AlphaSpec("ST_Reversal_5D", "-rank(ts_delta(close, 5) / delay(close, 5))", alpha_short_term_reversal),
    AlphaSpec("VolScaled_Mom_20D", "rank(ts_delta(close, 20) / (ts_std(returns, 20) + 1e-6))", alpha_vol_scaled_momentum),
    AlphaSpec("VWAP_Range_Reversion", "-rank((close - vwap) / (high - low + 1e-6))", alpha_vwap_reversion),
    AlphaSpec("Vol_Price_Divergence", "-rank(ts_zscore(close, 10) * ts_zscore(volume, 10))", alpha_volume_price_divergence),
    AlphaSpec("Intraday_CLV_Pressure", "-rank(((2*close - high - low)/(high - low + 1e-6)) * (volume / ts_mean(volume, 20)))", alpha_intraday_clv_pressure),
    AlphaSpec("Overnight_Gap_Fade", "-rank((open - delay(close, 1)) / delay(close, 1))", alpha_overnight_gap_fade),
]


def run_alpha_sweep(
    data: Dict[str, np.ndarray],
    forward_returns: np.ndarray,
    sectors: np.ndarray,
    decays: tuple[int, ...] = (1, 3, 5, 10),
    cost_bps: float = 5.0,
) -> List[dict]:
    results = []
    for spec in ALPHA_LIBRARY:
        sig = spec.fn(data)
        for d in decays:
            metrics = backtest_cross_sectional_alpha(
                raw_signal=sig,
                forward_returns=forward_returns,
                sectors=sectors,
                decay_days=d,
                cost_bps=cost_bps,
            )
            results.append({
                "alpha": spec.name,
                "decay": d,
                "fast_expression": spec.fast_expression,
                **metrics,
            })
    results.sort(key=lambda r: r["fitness"], reverse=True)
    return results
