from __future__ import annotations

import pytest

from lobsim import LimitOrderBook, Order


def test_market_sweeps():
    b = LimitOrderBook()
    b.submit(Order(1, "sell", 100, 2))
    b.submit(Order(2, "sell", 101, 3))
    trades = b.submit(Order(3, "buy", 0, 4, order_type="market"))
    assert [t.price for t in trades] == [100, 101]
    assert sum(t.quantity for t in trades) == 4


def test_market_against_empty_returns_empty():
    b = LimitOrderBook()
    trades = b.submit(Order(1, "buy", 0, 1, order_type="market"))
    assert trades == []


def test_ioc_partial_does_not_rest():
    b = LimitOrderBook()
    b.submit(Order(1, "sell", 100, 2))
    trades = b.submit(Order(2, "buy", 100, 10, tif="ioc"))
    assert len(trades) == 1 and trades[0].quantity == 2
    assert b.best_bid() is None


def test_fok_unfillable_rejects_silently():
    b = LimitOrderBook()
    b.submit(Order(1, "sell", 100, 3))
    trades = b.submit(Order(2, "buy", 100, 5, tif="fok"))
    assert trades == []
    assert b.depth("sell", 100) == 3        # untouched


def test_fok_fully_fillable_succeeds():
    b = LimitOrderBook()
    b.submit(Order(1, "sell", 100, 5))
    b.submit(Order(2, "sell", 101, 5))
    trades = b.submit(Order(3, "buy", 101, 8, tif="fok"))
    assert sum(t.quantity for t in trades) == 8
