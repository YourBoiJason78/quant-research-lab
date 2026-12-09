import numpy as np
from worldquant.alphas import ALPHA_LIBRARY, run_alpha_sweep


def _make_synthetic_ohlcv(T: int = 400, N: int = 80, seed: int = 99):
    rng = np.random.default_rng(seed)
    sectors = np.arange(N) % 8
    # Mean-reverting idiosyncratic noise + common factor
    mkt = rng.normal(0.0003, 0.01, size=(T, 1))
    idio = np.zeros((T, N))
    for t in range(1, T):
        idio[t] = -0.25 * idio[t - 1] + rng.normal(0, 0.018, size=N)
    ret = mkt + idio
    close = 100.0 * np.exp(np.cumsum(ret, axis=0))
    open_px = close * np.exp(rng.normal(0, 0.004, size=(T, N)))
    high = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0, 0.006, size=(T, N))))
    low = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0, 0.006, size=(T, N))))
    vwap = (high + low + close) / 3.0
    volume = rng.lognormal(mean=12.0, sigma=0.5, size=(T, N))

    # Delay=1 execution: signal at t trades forward return at t+1
    fwd_ret = np.zeros_like(ret)
    fwd_ret[:-1] = ret[1:]
    data = {"open": open_px, "high": high, "low": low, "close": close, "vwap": vwap, "volume": volume}
    return data, fwd_ret, sectors


def test_alpha_library_shapes_and_sweep():
    data, fwd_ret, sectors = _make_synthetic_ohlcv()
    for spec in ALPHA_LIBRARY:
        out = spec.fn(data)
        assert out.shape == data["close"].shape
        assert not np.isnan(out).any()

    ranked = run_alpha_sweep(data, fwd_ret, sectors, decays=(1, 3, 5), cost_bps=3.0)
    assert len(ranked) == len(ALPHA_LIBRARY) * 3
    assert ranked[0]["annualized_sharpe"] > 1.0
