# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Compiled limit order book with price-time priority.

Book state is all C/C++ (see ``_structs.pxd``): each side is a ``Ladder`` of
``PriceLevel`` FIFOs, and ``_by_id`` indexes every ``RestingOrder`` for O(1)
cancel. Python objects exist only at the API boundary: ``Order`` in, ``Trade``
out, and ``events`` dicts built on read.

Error contract (shared with ``reference.py``): a malformed order or call is a
caller bug and raises (after logging a ``reject`` event for orders); a market
outcome is only ever an event: ``reject`` (post-only would take), ``expire``
(unfilled IOC / FOK / market quantity), ``cancel_reject``, ``stp_cancel_*``.
"""

from operator import index as _py_index

from libc.stdlib cimport free, malloc
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector
from cython.operator cimport dereference as deref, preincrement as inc

from lobsim.engine._events cimport (
    EV_CANCEL, EV_CANCEL_REJECT, EV_EXPIRE, EV_MODIFY_REDUCE, EV_REJECT, EV_REST,
    EV_STP_CANCEL_AGGRESSOR, EV_STP_CANCEL_RESTING, EV_SUBMIT, EV_TRADE, Event,
    EventKind, R_DUPLICATE_ORDER_ID, R_FOK, R_IOC, R_MARKET,
    R_NON_POSITIVE_PRICE, R_NON_POSITIVE_QUANTITY, R_POST_ONLY_WOULD_TAKE, Reason,
    event_to_dict, new_event,
)
from lobsim.engine._price_level cimport is_empty, new_level, push_back, unlink
from lobsim.engine._structs cimport (
    BUY, FOK, GTC, IOC, LIMIT, MARKET, SELL, STP_CANCEL_BOTH, STP_CANCEL_OLDEST,
    STP_NONE, i64, Ladder, ladder_key, opposite, OrderType, PriceLevel,
    RestingOrder, Side, side_name, StpMode, TimeInForce, order_type_name,
)

_SIDES = ("buy", "sell")
_ORDER_TYPES = ("limit", "market")
_TIFS = ("gtc", "ioc", "fok")
_STP_MODES = ("none", "cancel_newest", "cancel_oldest", "cancel_both")


cdef int _parse(str value, tuple names, str what) except -1:
    """Position of ``value`` in ``names``, which matches the C enum order."""
    try:
        return names.index(value)
    except ValueError:
        raise ValueError(f"invalid {what}: {value!r}") from None


cdef inline i64 _as_int(object value, str what) except? -1:
    """Integers (incl. numpy ints) only; a float would silently lose ticks."""
    if type(value) is int:
        return value        # C conversion; OverflowError outside int64
    return _coerce_int(value, what)


cdef i64 _coerce_int(object value, str what) except? -1:
    """Slow path of ``_as_int``: non-``int`` integers, and range errors."""
    if type(value) is not int:
        try:
            value = _py_index(value)
        except TypeError:
            raise TypeError(
                f"{what} must be an integer, got {type(value).__name__}") from None
    try:
        return value        # C conversion; raises OverflowError outside int64
    except OverflowError:
        raise OverflowError(f"{what} out of int64 range: {value}") from None


# ===================================================================== boundary

cdef class Order:
    """An immutable order as submitted; the book copies what it needs.

    ``post_only`` (GTC limits only): rejected instead of trading on arrival.
    """

    cdef readonly i64 order_id
    cdef readonly i64 price
    cdef readonly i64 quantity
    cdef readonly i64 timestamp
    cdef readonly i64 trader_id
    cdef readonly bint post_only
    cdef Side _side
    cdef OrderType _type
    cdef TimeInForce _tif

    def __init__(self, order_id, str side, price, quantity, timestamp=0,
                 trader_id=0, str order_type="limit", str tif="gtc",
                 bint post_only=False):
        self.order_id = _as_int(order_id, "order_id")
        self.price = _as_int(price, "price")
        self.quantity = _as_int(quantity, "quantity")
        self.timestamp = _as_int(timestamp, "timestamp")
        self.trader_id = _as_int(trader_id, "trader_id")
        self._side = <Side>_parse(side, _SIDES, "side")
        self._type = <OrderType>_parse(order_type, _ORDER_TYPES, "order_type")
        self._tif = <TimeInForce>_parse(tif, _TIFS, "tif")
        self.post_only = post_only
        if post_only and (self._type != LIMIT or self._tif != GTC):
            raise ValueError("post_only requires a GTC limit order")

    @property
    def side(self):
        return side_name(self._side)

    @property
    def order_type(self):
        return order_type_name(self._type)

    @property
    def tif(self):
        return _TIFS[self._tif]

    def __repr__(self):
        return (f"Order(order_id={self.order_id}, side={self.side!r}, "
                f"price={self.price}, quantity={self.quantity}, "
                f"timestamp={self.timestamp}, trader_id={self.trader_id}, "
                f"order_type={self.order_type!r}, tif={self.tif!r}, "
                f"post_only={bool(self.post_only)})")


cdef class Trade:
    """One fill between an incoming (aggressor) and a resting (passive) order."""

    cdef readonly i64 trade_id
    cdef readonly i64 price
    cdef readonly i64 quantity
    cdef readonly i64 aggressor_order_id
    cdef readonly i64 aggressor_trader_id
    cdef readonly i64 passive_order_id
    cdef readonly i64 passive_trader_id
    cdef readonly i64 timestamp
    cdef Side _aggressor_side

    @property
    def aggressor_side(self):
        return side_name(self._aggressor_side)

    def _key(self):
        return (self.trade_id, self.price, self.quantity,
                self.aggressor_order_id, self.aggressor_trader_id,
                self._aggressor_side, self.passive_order_id,
                self.passive_trader_id, self.timestamp)

    def __eq__(self, other):
        if not isinstance(other, Trade):
            return NotImplemented
        return self._key() == (<Trade>other)._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        return (f"Trade(trade_id={self.trade_id}, price={self.price}, "
                f"quantity={self.quantity}, "
                f"aggressor_order_id={self.aggressor_order_id}, "
                f"aggressor_trader_id={self.aggressor_trader_id}, "
                f"aggressor_side={self.aggressor_side!r}, "
                f"passive_order_id={self.passive_order_id}, "
                f"passive_trader_id={self.passive_trader_id}, "
                f"timestamp={self.timestamp})")


cdef inline bint _crosses(Order order, i64 level_price) noexcept:
    """Would a limit ``order`` trade at ``level_price``?"""
    if order._side == BUY:
        return level_price <= order.price
    return level_price >= order.price


# ========================================================================= book

cdef class LimitOrderBook:
    cdef Ladder _bids
    cdef Ladder _asks
    cdef unordered_map[i64, RestingOrder*] _by_id
    cdef vector[Event] _events
    cdef i64 _next_trade_id
    cdef StpMode _stp

    def __cinit__(self, str stp_mode="none"):
        self._stp = <StpMode>_parse(stp_mode, _STP_MODES, "stp_mode")
        self._next_trade_id = 0

    def __dealloc__(self):
        _free_ladder(&self._bids)
        _free_ladder(&self._asks)

    cdef inline Ladder* _ladder(self, Side side) noexcept:
        return &self._bids if side == BUY else &self._asks

    # ---------------------------------------------------------------- queries

    @property
    def stp_mode(self):
        return _STP_MODES[self._stp]

    def best_bid(self):
        return None if self._bids.empty() else _best(&self._bids).price

    def best_ask(self):
        return None if self._asks.empty() else _best(&self._asks).price

    def mid_tick(self):
        if self._bids.empty() or self._asks.empty():
            return None
        return (_best(&self._bids).price + _best(&self._asks).price) / 2.0

    def spread_ticks(self):
        if self._bids.empty() or self._asks.empty():
            return None
        return _best(&self._asks).price - _best(&self._bids).price

    def depth(self, str side, price):
        cdef Side s = BUY if side == "buy" else SELL
        cdef Ladder* ladder = self._ladder(s)
        cdef Ladder.iterator it = ladder.find(ladder_key(s, _as_int(price, "price")))
        return 0 if it == ladder.end() else deref(it).second.total_quantity

    def total_depth(self, str side):
        cdef Ladder* ladder = self._ladder(BUY if side == "buy" else SELL)
        cdef Ladder.iterator it = ladder.begin()
        cdef i64 total = 0
        while it != ladder.end():
            total += deref(it).second.total_quantity
            inc(it)
        return total

    def bid_levels(self, max_levels=None):
        """[(price, total_quantity, order_count)], best first, at most ``max_levels``."""
        return _level_summary(&self._bids, _limit(max_levels))

    def ask_levels(self, max_levels=None):
        """[(price, total_quantity, order_count)], best first, at most ``max_levels``."""
        return _level_summary(&self._asks, _limit(max_levels))

    def queue_ahead(self, order_id):
        """Total quantity resting ahead of ``order_id`` in its price level's FIFO."""
        cdef unordered_map[i64, RestingOrder*].iterator it = self._by_id.find(
            _as_int(order_id, "order_id"))
        if it == self._by_id.end():
            raise KeyError(f"order {order_id} not found")
        cdef RestingOrder* node = deref(it).second.level.head
        cdef RestingOrder* target = deref(it).second
        cdef i64 ahead = 0
        while node != target:
            ahead += node.quantity
            node = node.next
        return ahead

    def order_count(self):
        return self._by_id.size()

    def contains(self, order_id):
        return self._by_id.count(_as_int(order_id, "order_id")) > 0

    # -------------------------------------------------------------- event log

    @property
    def events(self):
        """Event log as a list of dicts, rebuilt on each access."""
        cdef size_t i
        return [event_to_dict(&self._events[i]) for i in range(self._events.size())]

    def clear_events(self):
        self._events.clear()

    # --------------------------------------------------------------- commands

    def submit(self, Order order not None):
        """Match ``order`` against the book and rest any remainder; return trades.

        Only GTC limit remainders rest; IOC, FOK and market leftovers expire.
        FOK limits trade only if the book can fill them completely.
        """
        if order.quantity <= 0:
            self._log_reject(order, R_NON_POSITIVE_QUANTITY)
            raise ValueError("quantity must be positive")
        if self._by_id.count(order.order_id):
            self._log_reject(order, R_DUPLICATE_ORDER_ID)
            raise ValueError(f"duplicate order_id: {order.order_id}")
        if order._type == LIMIT and order.price <= 0:
            self._log_reject(order, R_NON_POSITIVE_PRICE)
            raise ValueError("limit price must be positive")
        cdef list trades = []
        if order.post_only and self._would_take(order):
            self._log_reject(order, R_POST_ONLY_WOULD_TAKE)
            return trades
        self._log_submit(order)

        cdef i64 remaining
        if order._type == MARKET:
            remaining = self._match(order, trades)
            self._log_expire(order, remaining, R_MARKET)
            return trades
        if order._tif == FOK and not self._can_fill_completely(order):
            self._log_expire(order, order.quantity, R_FOK)
            return trades
        remaining = self._match(order, trades)
        if remaining > 0 and order._tif == GTC:
            self._rest(order, remaining)
        else:
            self._log_expire(order, remaining, R_IOC if order._tif == IOC else R_FOK)
        return trades

    def cancel(self, order_id):
        """Remove a resting order; False (and a ``cancel_reject``) if absent."""
        return self._cancel(_as_int(order_id, "order_id"), EV_CANCEL)

    def modify_reduce(self, order_id_, new_quantity_):
        """Shrink a resting order in place, keeping its queue priority."""
        cdef i64 order_id = _as_int(order_id_, "order_id")
        cdef i64 new_quantity = _as_int(new_quantity_, "new_quantity")
        if new_quantity <= 0:
            raise ValueError("new_quantity must be positive")
        cdef unordered_map[i64, RestingOrder*].iterator it = self._by_id.find(order_id)
        if it == self._by_id.end():
            raise KeyError(f"order {order_id} not found")
        cdef RestingOrder* resting = deref(it).second
        if new_quantity > resting.quantity:
            raise ValueError("modify_reduce cannot increase quantity "
                             "(use cancel + new submit)")
        resting.level.total_quantity -= resting.quantity - new_quantity
        resting.quantity = new_quantity

        cdef Event e = new_event(EV_MODIFY_REDUCE, order_id)
        e.quantity = new_quantity
        self._events.push_back(e)

    cdef bint _cancel(self, i64 order_id, EventKind kind) except -1:
        """Remove a resting order, logging ``kind`` (a user or an STP cancel)."""
        cdef unordered_map[i64, RestingOrder*].iterator it = self._by_id.find(order_id)
        if it == self._by_id.end():
            self._events.push_back(new_event(EV_CANCEL_REJECT, order_id))
            return False
        cdef RestingOrder* resting = deref(it).second
        self._by_id.erase(it)
        self._remove(resting)
        self._events.push_back(new_event(kind, order_id))
        return True

    # --------------------------------------------------------------- matching

    cdef i64 _match(self, Order order, list trades) except -1:
        """Trade against the opposite side, best price first; return unfilled qty."""
        cdef Ladder* book = self._ladder(opposite(order._side))
        cdef i64 remaining = order.quantity
        cdef PriceLevel* best
        while remaining > 0 and not book.empty():
            best = _best(book)
            if order._type == LIMIT and not _crosses(order, best.price):
                break
            if self._is_self_trade(order, best.head):
                if not self._prevent_self_trade(order, best.head):
                    return 0
                continue
            remaining -= self._fill(order, best.head, remaining, trades)
        return remaining

    cdef bint _would_take(self, Order order) noexcept:
        """Would this limit order trade on arrival? (post-only check)"""
        cdef Ladder* book = self._ladder(opposite(order._side))
        return not book.empty() and _crosses(order, _best(book).price)

    cdef bint _can_fill_completely(self, Order order) noexcept:
        """FOK pre-check: is there enough crossing liquidity for the whole order?

        Under STP the aggressor's own resting orders are not fillable:
        cancel_oldest skips past them, the other modes stop matching there.
        """
        cdef Ladder* book = self._ladder(opposite(order._side))
        cdef Ladder.iterator it = book.begin()
        cdef i64 needed = order.quantity
        cdef bint stp_active = self._stp != STP_NONE and order.trader_id != 0
        cdef PriceLevel* lvl
        cdef RestingOrder* resting
        while it != book.end():
            lvl = deref(it).second
            if not _crosses(order, lvl.price):
                return False
            if not stp_active:
                if lvl.total_quantity >= needed:
                    return True
                needed -= lvl.total_quantity
            else:
                resting = lvl.head
                while resting != NULL:
                    if self._is_self_trade(order, resting):
                        if self._stp != STP_CANCEL_OLDEST:
                            return False
                    elif resting.quantity >= needed:
                        return True
                    else:
                        needed -= resting.quantity
                    resting = resting.next
            inc(it)
        return False

    cdef i64 _fill(self, Order order, RestingOrder* passive, i64 wanted,
                   list trades) except -1:
        """Trade with one resting order at its price; return the quantity filled."""
        cdef PriceLevel* lvl = passive.level
        cdef i64 qty = wanted if wanted < passive.quantity else passive.quantity
        trades.append(self._record_trade(order, passive, lvl.price, qty))
        if qty == passive.quantity:
            self._by_id.erase(passive.order_id)
            self._remove(passive)
        else:
            passive.quantity -= qty
            lvl.total_quantity -= qty
        return qty

    cdef inline bint _is_self_trade(self, Order order, RestingOrder* resting) noexcept:
        return (self._stp != STP_NONE and order.trader_id != 0
                and resting.trader_id == order.trader_id)

    cdef bint _prevent_self_trade(self, Order order, RestingOrder* resting) except -1:
        """Apply the STP mode; return True if the aggressor keeps matching."""
        if self._stp == STP_CANCEL_OLDEST:
            self._cancel(resting.order_id, EV_STP_CANCEL_RESTING)
            return True
        if self._stp == STP_CANCEL_BOTH:
            self._cancel(resting.order_id, EV_STP_CANCEL_RESTING)
        self._events.push_back(new_event(EV_STP_CANCEL_AGGRESSOR, order.order_id))
        return False

    cdef Trade _record_trade(self, Order order, RestingOrder* passive, i64 price,
                             i64 qty):
        cdef Trade trade = Trade.__new__(Trade)
        trade.trade_id = self._next_trade_id
        trade.price = price
        trade.quantity = qty
        trade.aggressor_order_id = order.order_id
        trade.aggressor_trader_id = order.trader_id
        trade._aggressor_side = order._side
        trade.passive_order_id = passive.order_id
        trade.passive_trader_id = passive.trader_id
        trade.timestamp = order.timestamp

        cdef Event e = new_event(EV_TRADE, order.order_id)
        e.side = order._side
        e.trader_id = order.trader_id
        e.price = price
        e.quantity = qty
        e.trade_id = self._next_trade_id
        e.passive_order_id = passive.order_id
        e.passive_trader_id = passive.trader_id
        self._events.push_back(e)

        self._next_trade_id += 1
        return trade

    # ---------------------------------------------------------------- storage

    cdef void _rest(self, Order order, i64 quantity) except *:
        """Queue the unfilled part of ``order`` at the back of its price level."""
        cdef Ladder* ladder = self._ladder(order._side)
        cdef i64 key = ladder_key(order._side, order.price)
        cdef Ladder.iterator it = ladder.find(key)
        cdef PriceLevel* lvl
        if it != ladder.end():
            lvl = deref(it).second
        else:
            lvl = new_level(order.price)
            if lvl == NULL:
                raise MemoryError()
            deref(ladder)[key] = lvl

        cdef RestingOrder* resting = <RestingOrder*>malloc(sizeof(RestingOrder))
        if resting == NULL:
            raise MemoryError()
        resting.order_id = order.order_id
        resting.trader_id = order.trader_id
        resting.price = order.price
        resting.quantity = quantity
        resting.side = order._side
        push_back(lvl, resting)
        self._by_id[order.order_id] = resting

        cdef Event e = new_event(EV_REST, order.order_id)
        e.side = order._side
        e.price = order.price
        e.quantity = quantity
        self._events.push_back(e)

    cdef void _remove(self, RestingOrder* resting) noexcept:
        """Unlink and free a resting order, dropping its level if now empty.

        The caller is responsible for erasing it from ``_by_id``.
        """
        cdef PriceLevel* lvl = resting.level
        unlink(lvl, resting)
        if is_empty(lvl):
            self._ladder(resting.side).erase(ladder_key(resting.side, lvl.price))
            free(lvl)
        free(resting)

    cdef void _log_reject(self, Order order, Reason reason) noexcept:
        cdef Event e = new_event(EV_REJECT, order.order_id)
        e.reason = reason
        self._events.push_back(e)

    cdef void _log_expire(self, Order order, i64 quantity, Reason reason) noexcept:
        """Log unfilled quantity an IOC / FOK / market order drops, if any."""
        if quantity <= 0:
            return
        cdef Event e = new_event(EV_EXPIRE, order.order_id)
        e.quantity = quantity
        e.reason = reason
        self._events.push_back(e)

    cdef void _log_submit(self, Order order) noexcept:
        cdef Event e = new_event(EV_SUBMIT, order.order_id)
        e.side = order._side
        e.order_type = order._type
        e.price = order.price
        e.quantity = order.quantity
        e.timestamp = order.timestamp
        self._events.push_back(e)

    # ------------------------------------------------------------- invariants

    def assert_invariants(self):
        """Check the book is uncrossed and every index and link is consistent."""
        b, a = self.best_bid(), self.best_ask()
        if b is not None and a is not None:
            assert b < a, f"book crossed: bid={b}, ask={a}"

        cdef unordered_map[i64, RestingOrder*].iterator it = self._by_id.begin()
        cdef RestingOrder* resting
        cdef Ladder* ladder
        cdef Ladder.iterator lvl_it
        while it != self._by_id.end():
            resting = deref(it).second
            assert resting.order_id == deref(it).first
            ladder = self._ladder(resting.side)
            lvl_it = ladder.find(ladder_key(resting.side, resting.price))
            assert lvl_it != ladder.end(), \
                f"order {resting.order_id} has no price level"
            assert deref(lvl_it).second == resting.level, \
                f"order {resting.order_id} points at the wrong level"
            inc(it)

        cdef i64 n_resting = (_check_ladder(&self._bids, BUY)
                              + _check_ladder(&self._asks, SELL))
        assert n_resting == <i64>self._by_id.size(), \
            f"{n_resting} orders on the book but {self._by_id.size()} indexed"


# ============================================================ ladder helpers

cdef inline PriceLevel* _best(Ladder* ladder) noexcept:
    """Best level of a non-empty ladder."""
    return deref(ladder.begin()).second


cdef i64 _limit(object max_levels) except -1:
    if max_levels is None:
        return 0x3FFFFFFFFFFFFFFF
    cdef i64 n = _as_int(max_levels, "max_levels")
    if n < 0:
        raise ValueError("max_levels must be non-negative")
    return n


cdef list _level_summary(Ladder* ladder, i64 limit):
    cdef list out = []
    cdef Ladder.iterator it = ladder.begin()
    cdef PriceLevel* lvl
    while it != ladder.end() and limit != 0:
        lvl = deref(it).second
        out.append((lvl.price, lvl.total_quantity, lvl.order_count))
        inc(it)
        limit -= 1
    return out


cdef void _free_ladder(Ladder* ladder) noexcept:
    cdef Ladder.iterator it = ladder.begin()
    cdef RestingOrder* resting
    cdef RestingOrder* nxt
    while it != ladder.end():
        resting = deref(it).second.head
        while resting != NULL:
            nxt = resting.next
            free(resting)
            resting = nxt
        free(deref(it).second)
        inc(it)
    ladder.clear()


cdef i64 _check_ladder(Ladder* ladder, Side side) except -1:
    """Walk every level's FIFO, checking links and cached totals; return order count."""
    cdef Ladder.iterator it = ladder.begin()
    cdef PriceLevel* lvl
    cdef RestingOrder* node
    cdef RestingOrder* prev
    cdef i64 walk_total, walk_count, n_resting = 0
    while it != ladder.end():
        lvl = deref(it).second
        assert deref(it).first == ladder_key(side, lvl.price)
        assert not is_empty(lvl), f"empty level at {lvl.price}"
        walk_total = 0
        walk_count = 0
        prev = NULL
        node = lvl.head
        while node != NULL:
            assert node.prev == prev, "broken prev link"
            assert node.level == lvl and node.side == side and node.price == lvl.price
            walk_total += node.quantity
            walk_count += 1
            prev = node
            node = node.next
        assert prev == lvl.tail, "tail mismatch"
        assert walk_total == lvl.total_quantity, \
            f"level total_quantity mismatch: {walk_total} != {lvl.total_quantity}"
        assert walk_count == lvl.order_count, \
            f"level order_count mismatch: {walk_count} != {lvl.order_count}"
        n_resting += walk_count
        inc(it)
    return n_resting
