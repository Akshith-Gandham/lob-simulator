from __future__ import annotations

import pytest

from lobsim import LimitOrderBook, Order


def test_full_fill_aggressive_buy():
    b = LimitOrderBook()
    b.submit(Order(1, "sell", 100, 5))
    trades = b.submit(Order(2, "buy", 100, 5))
    assert len(trades) == 1
    assert trades[0].price == 100
    assert trades[0].quantity == 5
    assert trades[0].aggressor_order_id == 2
    assert trades[0].passive_order_id == 1
    assert b.best_bid() is None and b.best_ask() is None


def test_partial_fill_aggressor_rests():
    b = LimitOrderBook()
    b.submit(Order(1, "sell", 100, 3))
    trades = b.submit(Order(2, "buy", 100, 10))
    assert len(trades) == 1 and trades[0].quantity == 3
    assert b.best_bid() == 100
    assert b.depth("buy", 100) == 7


def test_partial_fill_passive_residue():
    """Aggressor smaller than head — head stays at front with reduced qty."""
    b = LimitOrderBook()
    b.submit(Order(1, "sell", 100, 10))
    trades = b.submit(Order(2, "buy", 100, 4))
    assert trades[0].quantity == 4
    assert b.depth("sell", 100) == 6
    trades2 = b.submit(Order(3, "buy", 100, 6))
    assert trades2[0].passive_order_id == 1


def test_fifo_at_same_price():
    b = LimitOrderBook()
    b.submit(Order(1, "buy", 100, 5))
    b.submit(Order(2, "buy", 100, 7))
    trades = b.submit(Order(3, "sell", 100, 6))
    assert len(trades) == 2
    assert trades[0].passive_order_id == 1 and trades[0].quantity == 5
    assert trades[1].passive_order_id == 2 and trades[1].quantity == 1
    assert b.depth("buy", 100) == 6


def test_sweep_multiple_levels():
    b = LimitOrderBook()
    b.submit(Order(1, "sell", 100, 2))
    b.submit(Order(2, "sell", 101, 3))
    b.submit(Order(3, "sell", 102, 4))
    trades = b.submit(Order(4, "buy", 102, 6))
    prices = [t.price for t in trades]
    qtys = [t.quantity for t in trades]
    assert prices == [100, 101, 102]
    assert qtys == [2, 3, 1]
    assert b.depth("sell", 102) == 3


def test_non_crossing_just_rests():
    b = LimitOrderBook()
    b.submit(Order(1, "sell", 101, 5))
    trades = b.submit(Order(2, "buy", 100, 5))
    assert trades == []
    assert b.best_bid() == 100 and b.best_ask() == 101


def test_cancel_preserves_priority_of_others():
    b = LimitOrderBook()
    b.submit(Order(1, "buy", 100, 5))
    b.submit(Order(2, "buy", 100, 7))
    b.submit(Order(3, "buy", 100, 2))
    b.cancel(2)
    trades = b.submit(Order(4, "sell", 100, 7))
    assert trades[0].passive_order_id == 1
    assert trades[1].passive_order_id == 3
