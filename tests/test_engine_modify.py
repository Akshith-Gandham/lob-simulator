from __future__ import annotations

import pytest

from lobsim import LimitOrderBook, Order


def test_reduce_keeps_priority():
    b = LimitOrderBook()
    b.submit(Order(1, "buy", 100, 5))
    b.submit(Order(2, "buy", 100, 5))
    b.modify_reduce(1, 2)
    trades = b.submit(Order(3, "sell", 100, 3))
    assert trades[0].passive_order_id == 1 and trades[0].quantity == 2
    assert trades[1].passive_order_id == 2 and trades[1].quantity == 1


def test_reduce_increase_rejected():
    b = LimitOrderBook()
    b.submit(Order(1, "buy", 100, 5))
    with pytest.raises(ValueError):
        b.modify_reduce(1, 10)


def test_reduce_to_zero_rejected():
    b = LimitOrderBook()
    b.submit(Order(1, "buy", 100, 5))
    with pytest.raises(ValueError):
        b.modify_reduce(1, 0)
