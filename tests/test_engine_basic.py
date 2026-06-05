from __future__ import annotations

import pytest

from lobsim import LimitOrderBook, Order


def test_empty_book_has_no_top():
    b = LimitOrderBook()
    assert b.best_bid() is None
    assert b.best_ask() is None
    assert b.mid_tick() is None
    assert b.spread_ticks() is None


def test_resting_buy_then_top_of_book():
    b = LimitOrderBook()
    b.submit(Order(1, "buy", 100, 5))
    assert b.best_bid() == 100
    assert b.best_ask() is None
    assert b.depth("buy", 100) == 5
    assert b.order_count() == 1


def test_zero_quantity_rejected():
    b = LimitOrderBook()
    with pytest.raises(ValueError):
        b.submit(Order(1, "buy", 100, 0))


def test_duplicate_id_rejected():
    b = LimitOrderBook()
    b.submit(Order(1, "buy", 100, 5))
    with pytest.raises(ValueError):
        b.submit(Order(1, "buy", 99, 1))


def test_cancel_round_trip():
    b = LimitOrderBook()
    b.submit(Order(1, "buy", 100, 5))
    assert b.cancel(1) is True
    assert b.cancel(1) is False
    assert b.best_bid() is None


def test_multi_level_top():
    b = LimitOrderBook()
    b.submit(Order(1, "buy", 100, 1))
    b.submit(Order(2, "buy", 101, 1))
    b.submit(Order(3, "buy", 99, 1))
    assert b.best_bid() == 101


def test_bid_ask_ladder_ordering():
    b = LimitOrderBook()
    b.submit(Order(1, "buy", 100, 3))
    b.submit(Order(2, "buy", 99, 2))
    b.submit(Order(3, "sell", 105, 4))
    b.submit(Order(4, "sell", 106, 1))
    bids = b.bid_levels()
    asks = b.ask_levels()
    assert bids == [(100, 3, 1), (99, 2, 1)]
    assert asks == [(105, 4, 1), (106, 1, 1)]
