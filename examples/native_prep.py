"""Minimal in-process Rust Gym smoke policy. No hidden state or JS calls."""

from collections.abc import Callable
from typing import Any


def make_policy(seat: int) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def act(view: dict[str, Any]) -> dict[str, Any]:
        if view["seat"] != seat:
            raise ValueError("wrong seat")
        if not any(view["hand"]):
            for slot, card in enumerate(view["shop"]["slots"]):
                if (
                    card
                    and not card["sold"]
                    and card["kind"] == "chess"
                    and card["price"] <= view["funds"]
                ):
                    return {"t": "g.buy", "slot": slot}
        return {"t": "g.ready", "ready": True}

    return act
