import numpy as np
from prosperity.engine import OrderDepth, ProsperityBacktester
from prosperity.strategies import AvellanedaStoikovMM, CointegratedPairsTrader
from worldquant.alpha_sim import backtest_cross_sectional_alpha


def test_avellaneda_stoikov_market_maker():
    rng = np.random.default_rng(42)
    steps = []
    mid = 10000
    for _ in range(300):
        mid += int(rng.choice([-1, 0, 1]))
        steps.append({
            "PEARLS": OrderDepth(
                buy_orders={mid - 2: 20, mid - 3: 30},
                sell_orders={mid + 2: -20, mid + 3: -30},
            )
        })
    bt = ProsperityBacktester({"PEARLS": 50})
    res = bt.run(AvellanedaStoikovMM("PEARLS", limit=50), steps)
    assert res["final_pnl"] > 0
    assert abs(res["final_positions"]["PEARLS"]) <= 50


def test_cointegrated_pairs_arb():
    rng = np.random.default_rng(7)
    steps = []
    base = 5000.0
    noise = 0.0
    for _ in range(250):
        base += rng.normal(0, 1.0)
        noise = 0.7 * noise + rng.normal(0, 3.0)
        pa = int(round(base + noise))
        pb = int(round(base))
        steps.append({
            "LEG_A": OrderDepth(buy_orders={pa - 1: 30}, sell_orders={pa + 1: -30}),
            "LEG_B": OrderDepth(buy_orders={pb - 1: 30}, sell_orders={pb + 1: -30}),
        })
    bt = ProsperityBacktester({"LEG_A": 50, "LEG_B": 50})
    res = bt.run(CointegratedPairsTrader("LEG_A", "LEG_B", hedge_ratio=1.0), steps)
    assert res["final_pnl"] > 0


def test_worldquant_alpha_evaluator():
    rng = np.random.default_rng(123)
    T, N = 504, 100
    sectors = np.arange(N) % 10
    true_alpha = rng.normal(0, 1, size=(T, N))
    fwd_ret = 0.015 * true_alpha + rng.normal(0, 0.02, size=(T, N))
    res = backtest_cross_sectional_alpha(true_alpha, fwd_ret, sectors, decay_days=3, cost_bps=2.0)
    assert res["annualized_sharpe"] > 1.5
    assert 0.0 < res["daily_turnover"] < 2.0
