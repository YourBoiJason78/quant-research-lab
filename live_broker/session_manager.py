from __future__ import annotations
import json
import os
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from live_broker.kite_runner import BrokerRiskLimits, KiteExecutionGateway, OrderIntent
from worldquant.alphas import alpha_vwap_reversion
from worldquant.alpha_sim import cs_rank

TOKEN_CACHE_PATH = Path.home() / ".kite_session_cache.json"


def get_login_url(api_key: str) -> str:
    return f"https://kite.zerodha.com/connect/login?v=3&api_key={api_key}"


def exchange_request_token(api_key: str, api_secret: str, request_token: str) -> str:
    from kiteconnect import KiteConnect
    kite = KiteConnect(api_key=api_key)
    session = kite.generate_session(request_token, api_secret=api_secret)
    access_token: str = session["access_token"]
    TOKEN_CACHE_PATH.write_text(
        json.dumps({"date": date.today().isoformat(), "access_token": access_token})
    )
    os.chmod(TOKEN_CACHE_PATH, 0o600)
    return access_token


def load_today_access_token() -> Optional[str]:
    if not TOKEN_CACHE_PATH.exists():
        return None
    payload = json.loads(TOKEN_CACHE_PATH.read_text())
    if payload.get("date") == date.today().isoformat():
        return payload.get("access_token")
    return None


def generate_rebalance_intents(
    symbols: List[str],
    ohlcv_window: Dict[str, np.ndarray],
    last_prices: np.ndarray,
    capital_per_leg: float = 15_000.0,
    top_k: int = 2,
    product: str = "CNC",
) -> List[OrderIntent]:
    """Converts cross-sectional alpha scores into bounded OrderIntents."""
    raw_scores = alpha_vwap_reversion(ohlcv_window)[-1]
    ranked = cs_rank(raw_scores[None, :])[0]
    order = np.argsort(ranked)

    intents: List[OrderIntent] = []
    # Long top_k highest-ranked symbols
    for idx in order[-top_k:]:
        px = float(last_prices[idx])
        qty = int(capital_per_leg // max(px, 1.0))
        if qty > 0:
            intents.append(
                OrderIntent(
                    tradingsymbol=symbols[idx],
                    exchange="NSE",
                    transaction_type="BUY",
                    quantity=qty,
                    price=round(px * 1.001, 2),
                    product=product,
                )
            )
    return intents


if __name__ == "__main__":
    api_key = os.environ.get("KITE_API_KEY", "paper_key")
    api_secret = os.environ.get("KITE_API_SECRET", "")
    live_mode = os.environ.get("KITE_LIVE", "0") == "1"

    token = load_today_access_token()
    if live_mode and not token:
        print("1. Open login URL and authenticate with 2FA:")
        print("  ", get_login_url(api_key))
        req_tok = input("2. Paste request_token from redirect URL: ").strip()
        token = exchange_request_token(api_key, api_secret, req_tok)
        print("Saved today's access_token to", TOKEN_CACHE_PATH)

    gw = KiteExecutionGateway(
        api_key=api_key,
        access_token=token,
        limits=BrokerRiskLimits(max_order_qty=25, max_notional_per_order=25_000.0, max_orders_per_second=5),
        live=live_mode,
    )

    syms = ["INFY", "TCS", "HDFCBANK", "ICICIBANK", "RELIANCE", "SBIN"]
    px = np.array([1520.0, 3480.0, 1690.0, 1280.0, 1310.0, 820.0])
    mock_window = {
        "open": px[None, :] * 0.995,
        "high": px[None, :] * 1.010,
        "low": px[None, :] * 0.990,
        "close": px[None, :] * np.array([[0.992, 1.008, 0.993, 1.007, 1.001, 0.994]]),
        "vwap": px[None, :],
        "volume": np.full((1, len(syms)), 1_000_000.0),
    }

    for intent in generate_rebalance_intents(syms, mock_window, px, capital_per_leg=10_000.0, top_k=2):
        print(gw.submit_order(intent))
