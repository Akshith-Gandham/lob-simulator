from __future__ import annotations

import json
from pathlib import Path

from lobsim import LimitOrderBook, Order

FIXTURE = Path(__file__).parent / "fixtures" / "recorded_session.json"


def test_golden_session_replay():
    data = json.loads(FIXTURE.read_text())
    b = LimitOrderBook()
    trades_observed = []
    for op in data["ops"]:
        if op["type"] == "limit":
            t = b.submit(Order(op["order_id"], op["side"], op["price"],
                               op["quantity"]))
            trades_observed.extend(t)
        elif op["type"] == "market":
            t = b.submit(Order(op["order_id"], op["side"], 0, op["quantity"],
                               order_type="market"))
            trades_observed.extend(t)
        elif op["type"] == "cancel":
            b.cancel(op["order_id"])
        else:
            raise AssertionError(f"unknown op type: {op['type']}")

    expected = data["expected_trades"]
    assert len(trades_observed) == len(expected)
    for got, want in zip(trades_observed, expected):
        assert got.aggressor_order_id == want["aggressor_order_id"]
        assert got.passive_order_id == want["passive_order_id"]
        assert got.price == want["price"]
        assert got.quantity == want["quantity"]

    state = data["expected_state"]
    assert b.best_bid() == state["best_bid"]
    assert b.best_ask() == state["best_ask"]
    assert b.order_count() == state["order_count"]
