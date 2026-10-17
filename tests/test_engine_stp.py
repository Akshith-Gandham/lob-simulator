from __future__ import annotations

import pytest

from lobsim import LimitOrderBook, Order
from lobsim.engine import _book, reference


def lim(oid, side, px, qty, trader):
    return Order(oid, side, px, qty, trader_id=trader)


def test_stp_none_allows_self_trade():
    b = LimitOrderBook("none")
    b.submit(lim(1, "sell", 100, 5, 7))
    trades = b.submit(lim(2, "buy", 100, 5, 7))
    assert len(trades) == 1


def test_stp_cancel_newest_drops_aggressor():
    b = LimitOrderBook("cancel_newest")
    b.submit(lim(1, "sell", 100, 5, 7))
    trades = b.submit(lim(2, "buy", 100, 5, 7))
    assert trades == []
    assert b.depth("sell", 100) == 5  # resting untouched


def test_stp_cancel_oldest_skips_resting():
    b = LimitOrderBook("cancel_oldest")
    b.submit(lim(1, "sell", 100, 5, 7))
    b.submit(lim(10, "sell", 100, 5, 99))     # different trader
    trades = b.submit(lim(2, "buy", 100, 5, 7))
    assert len(trades) == 1
    assert trades[0].passive_order_id == 10


def test_stp_cancel_both_drops_both():
    b = LimitOrderBook("cancel_both")
    b.submit(lim(1, "sell", 100, 5, 7))
    trades = b.submit(lim(2, "buy", 100, 5, 7))
    assert trades == []
    assert b.best_ask() is None


# FOK is all-or-nothing even when self-trade prevention removes liquidity
# mid-match: the pre-check must only count liquidity the order could take.

engines = pytest.mark.parametrize("eng", [_book, reference], ids=["cython", "python"])


def fok(eng, oid, side, px, qty, trader):
    return eng.Order(oid, side, px, qty, trader_id=trader, tif="fok")


@engines
def test_fok_ignores_own_orders_under_cancel_oldest(eng):
    b = eng.LimitOrderBook("cancel_oldest")
    b.submit(eng.Order(1, "sell", 100, 5, trader_id=7))   # own: would be cancelled
    b.submit(eng.Order(2, "sell", 101, 5, trader_id=9))
    trades = b.submit(fok(eng, 3, "buy", 101, 8, trader=7))
    assert trades == []
    assert b.best_bid() is None                           # nothing rested
    assert b.contains(1) and b.depth("sell", 101) == 5    # book untouched


@engines
def test_fok_stops_at_own_order_under_cancel_newest(eng):
    b = eng.LimitOrderBook("cancel_newest")
    b.submit(eng.Order(1, "sell", 100, 5, trader_id=9))
    b.submit(eng.Order(2, "sell", 100, 5, trader_id=7))   # own: halts matching
    trades = b.submit(fok(eng, 3, "buy", 100, 8, trader=7))
    assert trades == []
    assert b.depth("sell", 100) == 10


@engines
def test_fok_fills_past_own_order_under_cancel_oldest(eng):
    b = eng.LimitOrderBook("cancel_oldest")
    b.submit(eng.Order(1, "sell", 100, 5, trader_id=7))
    b.submit(eng.Order(2, "sell", 101, 10, trader_id=9))
    trades = b.submit(fok(eng, 3, "buy", 101, 8, trader=7))
    assert [(t.passive_order_id, t.quantity) for t in trades] == [(2, 8)]
    assert not b.contains(1) and b.best_bid() is None
