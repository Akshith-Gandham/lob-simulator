from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from lobsim import LimitOrderBook, Order


sides = st.sampled_from(["buy", "sell"])
prices = st.integers(min_value=90, max_value=110)
qtys = st.integers(min_value=1, max_value=20)
ids = st.integers(min_value=1, max_value=10_000)

add_op = st.tuples(st.just("add"), ids, sides, prices, qtys)
cancel_op = st.tuples(st.just("cancel"), ids, sides, prices, qtys)
op = st.one_of(add_op, cancel_op)


@settings(deadline=None, max_examples=80,
          suppress_health_check=[HealthCheck.too_slow])
@given(ops=st.lists(op, min_size=0, max_size=120))
def test_invariants_hold_under_random_ops(ops):
    b = LimitOrderBook()
    used = set()
    for kind, oid, side, price, qty in ops:
        if kind == "add":
            if oid in used:
                continue
            try:
                b.submit(Order(oid, side, price, qty))
                used.add(oid)
            except (ValueError, KeyError):
                pass
        else:
            b.cancel(oid)
        b.assert_invariants()


@settings(deadline=None, max_examples=60)
@given(orders=st.lists(st.tuples(sides, prices, qtys), min_size=0, max_size=60))
def test_total_depth_matches_ladder(orders):
    b = LimitOrderBook()
    for i, (side, price, qty) in enumerate(orders):
        try:
            b.submit(Order(i + 1, side, price, qty))
        except (ValueError, KeyError):
            pass
    bid_ladder = sum(q for _, q, _ in b.bid_levels())
    ask_ladder = sum(q for _, q, _ in b.ask_levels())
    assert bid_ladder == b.total_depth("buy")
    assert ask_ladder == b.total_depth("sell")
