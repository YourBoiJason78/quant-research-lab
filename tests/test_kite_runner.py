from live_broker.kite_runner import BrokerRiskLimits, KiteExecutionGateway, OrderIntent


class DummyKiteClient:
    def __init__(self):
        self.calls = []

    def place_order(self, **kwargs):
        self.calls.append(kwargs)
        return "261209000123456"


def test_paper_mode_and_risk_guards():
    gw = KiteExecutionGateway(
        api_key="test_key",
        limits=BrokerRiskLimits(max_order_qty=10, max_notional_per_order=20_000.0, max_orders_per_second=2),
        live=False,
    )

    ok1 = gw.submit_order(OrderIntent("INFY", "NSE", "BUY", 5, 1500.0))
    assert ok1["status"] == "PAPER_FILLED"

    fat_finger = gw.submit_order(OrderIntent("INFY", "NSE", "BUY", 25, 1500.0))
    assert fat_finger["reason"] == "INVALID_OR_FAT_FINGER_QTY"

    ok2 = gw.submit_order(OrderIntent("TCS", "NSE", "SELL", 2, 3500.0))
    assert ok2["status"] == "PAPER_FILLED"

    ops_cap = gw.submit_order(OrderIntent("RELIANCE", "NSE", "BUY", 1, 2500.0))
    assert ops_cap["reason"] == "OPS_RATE_LIMIT_EXCEEDED"


def test_live_client_delegation_with_algo_id():
    dummy = DummyKiteClient()
    gw = KiteExecutionGateway(api_key="test_key", live=True, client=dummy)
    res = gw.submit_order(OrderIntent("INFY", "NSE", "BUY", 2, 1500.0, algo_id="WQ_REV_01"))
    assert res["status"] == "LIVE_SUBMITTED"
    assert res["order_id"] == "261209000123456"
    assert dummy.calls[0]["algo_id"] == "WQ_REV_01"
