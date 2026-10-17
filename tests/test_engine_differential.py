"""Compiled engine vs pure-Python reference: identical behaviour on random op streams."""
from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from lobsim.engine import _book as cy
from lobsim.engine import reference as py

sides = st.sampled_from(["buy", "sell"])
ids = st.integers(min_value=1, max_value=60)
traders = st.integers(min_value=0, max_value=3)

prices = st.one_of(st.integers(95, 105), st.integers(95, 105), st.sampled_from([0, -1]))
# (tif, post_only); post-only is only valid on GTC limits
flags = st.sampled_from([("gtc", False), ("gtc", False), ("gtc", True),
                         ("ioc", False), ("fok", False)])
limit_op = st.tuples(st.just("limit"), ids, sides, prices, st.integers(0, 20),
                     traders, flags).map(lambda t: (*t[:6], *t[6]))
market_op = st.tuples(st.just("market"), ids, sides, st.integers(1, 30), traders)
cancel_op = st.tuples(st.just("cancel"), ids)
modify_op = st.tuples(st.just("modify"), ids, st.integers(0, 20))
ops = st.lists(st.one_of(limit_op, limit_op, market_op, cancel_op, modify_op),
               max_size=150)


def _trade_key(t):
    return (t.trade_id, t.price, t.quantity, t.aggressor_order_id,
            t.aggressor_trader_id, t.aggressor_side, t.passive_order_id,
            t.passive_trader_id, t.timestamp)


def _apply(mod, book, op, ts):
    """Run one op; return a comparable outcome (result or exception type)."""
    kind = op[0]
    try:
        if kind == "limit":
            _, oid, side, px, qty, trader, tif, post_only = op
            out = book.submit(mod.Order(oid, side, px, qty, timestamp=ts,
                                        trader_id=trader, tif=tif,
                                        post_only=post_only))
            return [_trade_key(t) for t in out]
        if kind == "market":
            _, oid, side, qty, trader = op
            out = book.submit(mod.Order(oid, side, 0, qty, timestamp=ts,
                                        trader_id=trader, order_type="market"))
            return [_trade_key(t) for t in out]
        if kind == "cancel":
            return book.cancel(op[1])
        return book.modify_reduce(op[1], op[2])
    except (ValueError, KeyError) as exc:
        return type(exc)


def _assert_all_or_nothing(book, op, trades):
    filled = sum(t[2] for t in trades)
    assert filled in (0, op[4]), f"FOK partially filled {filled}/{op[4]}: {op}"
    assert not book.contains(op[1]), f"FOK remainder rested: {op}"


def _state(book):
    return (book.best_bid(), book.best_ask(), book.mid_tick(),
            book.spread_ticks(), book.bid_levels(), book.ask_levels(),
            book.order_count(), book.total_depth("buy"), book.total_depth("sell"))


@settings(deadline=None, max_examples=300,
          suppress_health_check=[HealthCheck.too_slow])
@given(ops=ops,
       stp=st.sampled_from(["none", "cancel_newest", "cancel_oldest", "cancel_both"]))
def test_compiled_matches_reference(ops, stp):
    a, b = cy.LimitOrderBook(stp), py.LimitOrderBook(stp)
    for ts, op in enumerate(ops):
        outcome = _apply(cy, a, op, ts)
        assert outcome == _apply(py, b, op, ts), op
        assert _state(a) == _state(b), op
        a.assert_invariants()
        if op[0] == "limit" and op[6] == "fok" and isinstance(outcome, list):
            _assert_all_or_nothing(a, op, outcome)
    assert a.events == b.events
    for oid in range(1, 61):
        assert a.contains(oid) == b.contains(oid)
        for side in ("buy", "sell"):
            for px in range(95, 106):
                assert a.depth(side, px) == b.depth(side, px)


def test_order_validation_matches_reference():
    for kwargs in ({"side": "hold"}, {"order_type": "stop"}, {"tif": "day"}):
        args = {"order_id": 1, "side": "buy", "price": 100, "quantity": 1, **kwargs}
        for mod in (cy, py):
            try:
                mod.Order(**args)
            except ValueError:
                continue
            raise AssertionError(f"{mod.__name__} accepted {kwargs}")


def test_none_order_rejected():
    try:
        cy.LimitOrderBook().submit(None)
    except TypeError:
        return
    raise AssertionError("submit(None) should raise TypeError")


def test_non_integer_inputs_rejected_alike():
    import numpy as np
    for mod in (cy, py):
        for bad in (100.7, np.float64(3.0), "5"):
            try:
                mod.Order(1, "buy", bad, 1)
            except TypeError:
                pass
            else:
                raise AssertionError(f"{mod.__name__} accepted price {bad!r}")
        assert mod.Order(1, "buy", np.int64(100), np.int32(5)).quantity == 5
        for big in (2 ** 63, -(2 ** 63) - 1):
            try:
                mod.Order(1, "buy", big, 1)
            except OverflowError:
                pass
            else:
                raise AssertionError(f"{mod.__name__} accepted price {big}")
        book = mod.LimitOrderBook()
        for call in (lambda: book.cancel(1.0), lambda: book.depth("buy", 1.5)):
            try:
                call()
            except TypeError:
                pass
            else:
                raise AssertionError(f"{mod.__name__} accepted a float id/price")
