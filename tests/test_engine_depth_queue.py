"""max_levels on the level queries and queue_ahead, on both engines."""
import pytest

from lobsim.engine import _book as cy
from lobsim.engine import reference as py

ENGINES = [cy, py]


def _book(mod):
    b = mod.LimitOrderBook()
    for oid, side, px, qty in [
        (1, "buy", 100, 5), (2, "buy", 100, 7), (3, "buy", 99, 4), (4, "buy", 98, 1),
        (5, "sell", 102, 3), (6, "sell", 102, 2), (7, "sell", 103, 9),
    ]:
        b.submit(mod.Order(oid, side, px, qty))
    return b


@pytest.mark.parametrize("mod", ENGINES)
def test_max_levels_truncates_best_first(mod):
    b = _book(mod)
    assert b.bid_levels(2) == [(100, 12, 2), (99, 4, 1)]
    assert b.ask_levels(1) == [(102, 5, 2)]
    assert b.bid_levels(0) == []
    assert b.bid_levels(10) == b.bid_levels() == [(100, 12, 2), (99, 4, 1), (98, 1, 1)]
    with pytest.raises(ValueError):
        b.bid_levels(-1)


@pytest.mark.parametrize("mod", ENGINES)
def test_queue_ahead_follows_fifo_and_updates(mod):
    b = _book(mod)
    assert b.queue_ahead(1) == 0
    assert b.queue_ahead(2) == 5
    assert b.queue_ahead(6) == 3
    b.modify_reduce(1, 2)
    assert b.queue_ahead(2) == 2
    b.cancel(1)
    assert b.queue_ahead(2) == 0
    b.submit(mod.Order(8, "buy", 100, 1))
    assert b.queue_ahead(8) == 7
    with pytest.raises(KeyError):
        b.queue_ahead(99)
