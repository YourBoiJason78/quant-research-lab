from __future__ import annotations
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from live_broker.portfolio_sync import run_daily_rebalance

IST = ZoneInfo("Asia/Kolkata")

# Add NSE trading holidays (YYYY-MM-DD) for the active year
NSE_HOLIDAYS_2027 = {
    "2027-01-26",
    "2027-03-08",
    "2027-03-22",
    "2027-03-26",
    "2027-04-14",
    "2027-05-01",
    "2027-08-15",
    "2027-10-02",
    "2027-10-29",
    "2027-12-25",
}


def is_nse_open_window(now_ist: datetime) -> tuple[bool, str]:
    if now_ist.weekday() >= 5:
        return False, f"Weekend ({now_ist.strftime('%A')})"
    date_str = now_ist.strftime("%Y-%m-%d")
    if date_str in NSE_HOLIDAYS_2027:
        return False, f"NSE holiday ({date_str})"
    mins = now_ist.hour * 60 + now_ist.minute
    if not (9 * 60 + 16 <= mins <= 15 * 60 + 25):
        return False, f"Outside NSE continuous session ({now_ist.strftime('%H:%M')} IST)"
    return True, "OK"


def main() -> None:
    now_ist = datetime.now(IST)
    ok, reason = is_nse_open_window(now_ist)
    if not ok and os.getenv("FORCE_RUN", "0") != "1":
        print(f"[{now_ist.isoformat()}] Skipping rebalance: {reason}")
        return

    live_mode = os.getenv("KITE_LIVE", "0") == "1"
    capital = float(os.getenv("TOTAL_CAPITAL", "25000"))
    print(f"[{now_ist.isoformat()}] Starting Nifty IT rebalance (live={live_mode}, capital={capital})")
    run_daily_rebalance(total_capital=capital, live=live_mode)


if __name__ == "__main__":
    main()
