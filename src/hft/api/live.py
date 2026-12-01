"""Live-trading boundary (stub). Paper trading is the focus; real-money integration is deliberately NOT implemented.

The shape is fixed so a real exchange adapter can be dropped in later without touching the API or the UI:
  * `BrokerReader`  - read-only account view (safe to expose).
  * `BrokerControl` - anything that can move money (must stay behind BOT_ENABLED_LIVE + an explicit adapter).
"""
from __future__ import annotations

from typing import Protocol

from hft.api.settings import get_settings


class LiveDisabled(RuntimeError):
    pass


class BrokerReader(Protocol):
    name: str

    def positions(self) -> list[dict]: ...
    def balances(self) -> dict: ...
    def open_orders(self) -> list[dict]: ...


class BrokerControl(Protocol):
    def place_order(self, symbol: str, side: str, qty: float, price: float | None) -> dict: ...
    def cancel_all(self, symbol: str) -> int: ...
    def kill_switch(self, reason: str) -> None: ...


class DisabledBroker:
    """Default adapter: reads return empty, writes raise."""
    name = "disabled"

    def positions(self) -> list[dict]:
        return []

    def balances(self) -> dict:
        return {}

    def open_orders(self) -> list[dict]:
        return []

    def place_order(self, *a, **k) -> dict:
        raise LiveDisabled("live trading is not enabled")

    def cancel_all(self, *a, **k) -> int:
        raise LiveDisabled("live trading is not enabled")

    def kill_switch(self, *a, **k) -> None:
        raise LiveDisabled("live trading is not enabled")


def get_broker() -> DisabledBroker:
    # A real adapter (e.g. Binance USDT-M) would be selected here once BOT_ENABLED_LIVE is on and credentials exist.
    return DisabledBroker()


def status() -> dict:
    b = get_broker()
    return {"enabled": get_settings().bot_enabled_live and b.name != "disabled", "adapter": b.name,
            "note": "Live trading is not implemented. Paper trading only."}
