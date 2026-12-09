from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import yfinance as yf
from worldquant.alphas import ts_delta, ts_mean, ts_std, ts_zscore
from worldquant.alpha_sim import backtest_cross_sectional_alpha

NIFTY_IT_TICKERS: List[str] = [
    "INFY.NS",
    "TCS.NS",
    "HCLTECH.NS",
    "TECHM.NS",
    "WIPRO.NS",
    "LTM.NS",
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
        if sym in raw["Close"].columns and raw["Close"][sym].dropna().shape[0] > 150:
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

    # Delay=1 forward close-to-close return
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


def alpha_vwap_trend(data: Dict[str, np.ndarray]) -> np.ndarray:
    # BRAIN: rank((close - vwap) / (high - low + 1e-6))
    spread = np.maximum(data["high"] - data["low"], 1e-6)
    return (data["close"] - data["vwap"]) / spread


def alpha_intraday_clv_breakout(data: Dict[str, np.ndarray]) -> np.ndarray:
    # BRAIN: rank(((2*close - high - low)/(high - low + 1e-6)) * (volume / ts_mean(volume, 20)))
    hl = np.maximum(data["high"] - data["low"], 1e-6)
    clv = (2.0 * data["close"] - data["high"] - data["low"]) / hl
    rel_vol = np.divide(
        data["volume"],
        ts_mean(data["volume"], 20),
        out=np.ones_like(clv),
        where=ts_mean(data["volume"], 20) > 1e-8,
    )
    return clv * rel_vol


def alpha_overnight_gap_momentum(data: Dict[str, np.ndarray]) -> np.ndarray:
    # BRAIN: rank((open - delay(close, 1)) / delay(close, 1))
    close = data["close"]
    gap = np.zeros_like(close)
    gap[1:] = (data["open"][1:] - close[:-1]) / np.maximum(close[:-1], 1e-8)
    return gap


def alpha_residual_mom_5d(data: Dict[str, np.ndarray]) -> np.ndarray:
    # BRAIN: group_neutralize(ts_delta(close, 5) / delay(close, 5), subindustry)
    close = data["close"]
    ret5 = np.zeros_like(close)
    ret5[5:] = (close[5:] - close[:-5]) / np.maximum(close[:-5], 1e-8)
    return ret5 - np.mean(ret5, axis=1, keepdims=True)


def alpha_vol_price_confirmation(data: Dict[str, np.ndarray]) -> np.ndarray:
    # BRAIN: rank(ts_zscore(close, 10) * ts_zscore(volume, 10))
    return ts_zscore(data["close"], 10) * ts_zscore(data["volume"], 10)


def alpha_low_vol_quality_mom(data: Dict[str, np.ndarray]) -> np.ndarray:
    # Smooth trend divided by realized volatility (penalizes erratic spikes)
    # BRAIN: rank((ts_delta(close, 10) / delay(close, 10)) / (ts_std(returns, 20) + 1e-6))
    close = data["close"]
    ret1 = np.zeros_like(close)
    ret1[1:] = (close[1:] - close[:-1]) / np.maximum(close[:-1], 1e-8)
    mom10 = np.zeros_like(close)
    mom10[10:] = (close[10:] - close[:-10]) / np.maximum(close[:-10], 1e-8)
    vol20 = ts_std(ret1, 20)
    return np.divide(mom10, vol20, out=np.zeros_like(close), where=vol20 > 1e-8)


def mine_nifty_it_alphas(period: str = "2y", cost_bps: float = 10.0) -> pd.DataFrame:
    syms, data, fwd_ret = fetch_sector_ohlcv(NIFTY_IT_TICKERS, period=period)
    print(f"Loaded {len(syms)} Nifty IT symbols ({data['close'].shape[0]} trading days): {syms}")
    sectors = np.zeros(len(syms), dtype=int)

    candidates = [
        ("VWAP_Trend", "rank((close - vwap) / (high - low + 1e-6))", alpha_vwap_trend),
        ("Intraday_CLV_Breakout", "rank(((2*close - high - low)/(high - low + 1e-6)) * (volume / ts_mean(volume, 20)))", alpha_intraday_clv_breakout),
        ("Overnight_Gap_Mom", "rank((open - delay(close, 1)) / delay(close, 1))", alpha_overnight_gap_momentum),
        ("IT_Residual_Mom_5D", "group_neutralize(ts_delta(close, 5) / delay(close, 5), subindustry)", alpha_residual_mom_5d),
        ("Vol_Price_Confirm", "rank(ts_zscore(close, 10) * ts_zscore(volume, 10))", alpha_vol_price_confirmation),
        ("LowVol_Quality_Mom_10D", "rank((ts_delta(close, 10) / delay(close, 10)) / (ts_std(returns, 20) + 1e-6))", alpha_low_vol_quality_mom),
    ]

    rows = []
    for name, expr, fn in candidates:
        sig = fn(data)
        for decay in (1, 3, 5, 10):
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

    return pd.DataFrame(rows).sort_values(by=["fitness", "sharpe"], ascending=False)


if __name__ == "__main__":
    results = mine_nifty_it_alphas(period="2y", cost_bps=10.0)
    print("\n=== Nifty IT Intra-Sector Alpha Leaderboard (2Y Daily, 10 bps Cost) ===")
    print(results.to_string(index=False))
