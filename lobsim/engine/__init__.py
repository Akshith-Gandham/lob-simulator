"""Limit order book matching engine.

``LimitOrderBook``, ``Order`` and ``Trade`` come from the compiled ``_book``
extension. ``lobsim.engine.reference`` is a pure-Python implementation with
identical behaviour, used as the test oracle and the benchmark baseline.

Layout:
    _structs.pxd      enums, RestingOrder / PriceLevel structs, Ladder
    _price_level.pxd  FIFO queue operations on one price level
    _events.pxd       event-log record and its dict form
    _book.pyx         Order, Trade, LimitOrderBook
    reference.py      pure-Python reference
"""

from lobsim.engine._book import LimitOrderBook, Order, Trade

__all__ = ["LimitOrderBook", "Order", "Trade"]
