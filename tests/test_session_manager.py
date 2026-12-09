import numpy as np
from live_broker.kite_runner import BrokerRiskLimits, KiteExecutionGateway
from live_broker.session_manager import generate_rebalance_intents, get_login_url


def test_login_url_format():
    url = get_login_url("abc123key")
    assert url == "https://kite.zerodha.com/connect/login?v=3&api_key=abc123key"


def test_alpha_to_paper_execution_pipeline():
    syms = ["INFY", "TCS", "HDFCBANK", "SBIN"]
    px = np.array([1500.0, 3500.0, 1700.0, 800.0])
    window = {
        "open": px[None, :],
        "high": px[None, :] * 1.01,
        "low": px[None, :] * 0.99,
        "close": px[None, :] * np.array([[0.991, 1.009, 0.994, 1.005]]),
        "vwap": px[None, :],
        "volume": np.full((1, 4), 500_000.0),
    }
    intents = generate_rebalance_intents(syms, window, px, capital_per_leg=10_000.0, top_k=2)
    assert len(intents) == 2

    gw = KiteExecutionGateway(
        api_key="paper",
        limits=BrokerRiskLimits(max_order_qty=50, max_notional_per_order=20_000.0),
        live=False,
    )
    results = [gw.submit_order(i) for i in intents]
    assert all(r["status"] == "PAPER_FILLED" for r in results)
