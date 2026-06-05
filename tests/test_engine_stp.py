from __future__ import annotations

from lobsim import LimitOrderBook, Order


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
