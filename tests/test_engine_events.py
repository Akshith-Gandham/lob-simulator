"""Event-log contract: every outcome is visible, market outcomes never raise."""
from __future__ import annotations

import pytest

from lobsim.engine import _book, reference

engines = pytest.mark.parametrize("eng", [_book, reference], ids=["cython", "python"])


def kinds(book):
    return [(e["type"], e.get("reason")) for e in book.events]


@engines
def test_invalid_orders_log_reject_then_raise(eng):
    b = eng.LimitOrderBook()
    b.submit(eng.Order(1, "buy", 100, 5))
    for order, reason in ((eng.Order(2, "buy", 100, 0), "non_positive_quantity"),
                          (eng.Order(1, "buy", 99, 1), "duplicate_order_id"),
                          (eng.Order(3, "buy", 0, 1), "non_positive_price"),
                          (eng.Order(4, "sell", -2, 1), "non_positive_price")):
        b.clear_events()
        with pytest.raises(ValueError):
            b.submit(order)
        assert kinds(b) == [("reject", reason)]


@engines
def test_market_order_price_is_not_validated(eng):
    b = eng.LimitOrderBook()
    b.submit(eng.Order(1, "sell", 100, 5))
    assert len(b.submit(eng.Order(2, "buy", 0, 2, order_type="market"))) == 1


@engines
def test_market_against_empty_book_expires(eng):
    b = eng.LimitOrderBook()
    assert b.submit(eng.Order(1, "buy", 0, 5, order_type="market")) == []
    assert b.events[-1] == {"type": "expire", "order_id": 1, "quantity": 5,
                            "reason": "market"}


@engines
def test_partial_market_and_ioc_remainders_expire(eng):
    b = eng.LimitOrderBook()
    b.submit(eng.Order(1, "sell", 100, 2))
    b.submit(eng.Order(2, "buy", 0, 5, order_type="market"))
    assert b.events[-1]["type"] == "expire" and b.events[-1]["quantity"] == 3
    b.submit(eng.Order(3, "sell", 100, 2))
    b.submit(eng.Order(4, "buy", 100, 7, tif="ioc"))
    assert b.events[-1] == {"type": "expire", "order_id": 4, "quantity": 5,
                            "reason": "ioc"}


@engines
def test_fully_filled_ioc_logs_no_expire(eng):
    b = eng.LimitOrderBook()
    b.submit(eng.Order(1, "sell", 100, 5))
    b.submit(eng.Order(2, "buy", 100, 5, tif="ioc"))
    assert b.events[-1]["type"] == "trade"


@engines
def test_fok_kill_expires_full_quantity(eng):
    b = eng.LimitOrderBook()
    b.submit(eng.Order(1, "sell", 100, 1))
    assert b.submit(eng.Order(2, "buy", 100, 5, tif="fok")) == []
    assert b.events[-1] == {"type": "expire", "order_id": 2, "quantity": 5,
                            "reason": "fok"}


@engines
def test_cancel_unknown_logs_cancel_reject(eng):
    b = eng.LimitOrderBook()
    assert b.cancel(42) is False
    assert b.events == [{"type": "cancel_reject", "order_id": 42}]


@engines
def test_stp_cancel_of_resting_order_is_labelled(eng):
    b = eng.LimitOrderBook("cancel_oldest")
    b.submit(eng.Order(1, "sell", 100, 1, trader_id=7))
    b.submit(eng.Order(2, "buy", 100, 1, trader_id=7))
    assert ("stp_cancel_resting", None) in kinds(b)
    assert ("cancel", None) not in kinds(b)


@engines
def test_post_only_rejected_when_it_would_take(eng):
    b = eng.LimitOrderBook()
    b.submit(eng.Order(1, "sell", 100, 5))
    assert b.submit(eng.Order(2, "buy", 100, 5, post_only=True)) == []
    assert not b.contains(2) and b.depth("sell", 100) == 5
    assert b.events[-1] == {"type": "reject", "order_id": 2,
                            "reason": "post_only_would_take"}


@engines
def test_post_only_rests_when_passive(eng):
    b = eng.LimitOrderBook()
    b.submit(eng.Order(1, "sell", 101, 5))
    assert b.submit(eng.Order(2, "buy", 100, 5, post_only=True)) == []
    assert b.contains(2) and b.best_bid() == 100


@engines
@pytest.mark.parametrize("kwargs", [{"tif": "ioc"}, {"tif": "fok"},
                                    {"order_type": "market"}])
def test_post_only_requires_gtc_limit(eng, kwargs):
    with pytest.raises(ValueError):
        eng.Order(1, "buy", 100, 1, post_only=True, **kwargs)


@engines
def test_submit_never_mutates_callers_order(eng):
    b = eng.LimitOrderBook()
    b.submit(eng.Order(1, "sell", 100, 3))
    order = eng.Order(2, "buy", 100, 5)
    b.submit(order)
    assert order.quantity == 5 and b.depth("buy", 100) == 2
