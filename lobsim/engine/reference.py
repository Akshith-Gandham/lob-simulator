"""Pure-Python reference implementation of the matching engine.

Behaviourally identical to the compiled ``lobsim.engine._book``; kept as the
oracle for differential tests and as the baseline for benchmarks.

Contract shared by both engines:

* A malformed order or call (non-integer fields, non-positive quantity or
  limit price, duplicate live order id) is a caller bug: ``submit`` logs a
  ``reject`` event and raises ``ValueError``.
* A market outcome is reported through the event log, never an exception:
  ``reject`` (post-only would take), ``expire`` (unfilled IOC / FOK / market
  quantity dropped), ``cancel_reject`` (unknown id), ``stp_cancel_*``.
"""
from __future__ import annotations

import itertools
import operator
from dataclasses import dataclass

from sortedcontainers import SortedDict

_I64_MIN, _I64_MAX = -(2 ** 63), 2 ** 63 - 1
_INT_FIELDS = ("order_id", "price", "quantity", "timestamp", "trader_id")


def _as_int(value, what: str) -> int:
    """Integers (incl. numpy ints) only; a float would silently lose ticks."""
    if type(value) is int:
        out = value
    else:
        try:
            out = operator.index(value)
        except TypeError:
            raise TypeError(
                f"{what} must be an integer, got {type(value).__name__}") from None
    if not _I64_MIN <= out <= _I64_MAX:
        raise OverflowError(f"{what} out of int64 range: {out}")
    return out


@dataclass
class Order:
    order_id: int
    side: str
    price: int
    quantity: int
    timestamp: int = 0
    trader_id: int = 0
    order_type: str = "limit"
    tif: str = "gtc"
    post_only: bool = False

    def __post_init__(self) -> None:
        d = self.__dict__
        for name in _INT_FIELDS:
            v = d[name]
            if type(v) is not int or not _I64_MIN <= v <= _I64_MAX:
                d[name] = _as_int(v, name)
        if self.side not in ("buy", "sell"):
            raise ValueError(f"invalid side: {self.side!r}")
        if self.order_type not in ("limit", "market"):
            raise ValueError(f"invalid order_type: {self.order_type!r}")
        if self.tif not in ("gtc", "ioc", "fok"):
            raise ValueError(f"invalid tif: {self.tif!r}")
        self.post_only = bool(self.post_only)
        if self.post_only and (self.order_type != "limit" or self.tif != "gtc"):
            raise ValueError("post_only requires a GTC limit order")


def _copy(order: Order) -> Order:
    """Shallow copy without re-running validation."""
    dup = object.__new__(Order)
    dup.__dict__.update(order.__dict__)
    return dup


@dataclass
class Trade:
    trade_id: int
    price: int
    quantity: int
    aggressor_order_id: int
    aggressor_trader_id: int
    aggressor_side: str
    passive_order_id: int
    passive_trader_id: int
    timestamp: int


class OrderNode:

    def __init__(self, order):
        self.order = order
        self.prev = None
        self.next = None


class PriceLevel:

    def __init__(self):
        self.head = None
        self.tail = None
        self.total_quantity = 0
        self.order_count = 0

    def push_back(self, node):
        if self.tail is None:
            self.head = node
            self.tail = node
            node.prev = None
            node.next = None
        else:
            node.prev = self.tail
            node.next = None
            self.tail.next = node
            self.tail = node
        self.total_quantity += node.order.quantity
        self.order_count += 1

    def remove(self, node):
        if node.prev is None:
            self.head = node.next
        else:
            node.prev.next = node.next
        if node.next is None:
            self.tail = node.prev
        else:
            node.next.prev = node.prev
        self.total_quantity -= node.order.quantity
        self.order_count -= 1

    @property
    def is_empty(self) -> bool:
        return self.head is None


class LimitOrderBook:

    def __init__(self, stp_mode = "none"):
        if stp_mode not in ("none", "cancel_newest", "cancel_oldest", "cancel_both"):
            raise ValueError(f"invalid stp_mode: {stp_mode!r}")
        self._bids = SortedDict()
        self._asks = SortedDict()
        self._orders_by_id = {}
        self.events = []
        self._next_trade_id = 0
        self.stp_mode = stp_mode

    # ---------------------------------------------------------------- queries

    def best_bid(self):
        if not self._bids:
            return None
        return -self._bids.peekitem(0)[0]

    def best_ask(self):
        if not self._asks:
            return None
        return self._asks.peekitem(0)[0]

    def mid_tick(self):
        b = self.best_bid()
        a = self.best_ask()
        if b is None or a is None:
            return None
        return (b + a) / 2.0

    def spread_ticks(self):
        b = self.best_bid()
        a = self.best_ask()
        if b is None or a is None:
            return None
        return a - b

    def depth(self, side, price):
        price = _as_int(price, "price")
        book = self._bids if side == "buy" else self._asks
        key = -price if side == "buy" else price
        level = book.get(key)
        return level.total_quantity if level is not None else 0

    def total_depth(self, side):
        book = self._bids if side == "buy" else self._asks
        return sum(lvl.total_quantity for lvl in book.values())

    def order_count(self):
        return len(self._orders_by_id)

    def contains(self, order_id):
        return _as_int(order_id, "order_id") in self._orders_by_id

    def bid_levels(self, max_levels=None):
        if max_levels is not None and _as_int(max_levels, "max_levels") < 0:
            raise ValueError("max_levels must be non-negative")
        return [(-k, lvl.total_quantity, lvl.order_count)
                for k, lvl in itertools.islice(self._bids.items(), max_levels)]

    def ask_levels(self, max_levels=None):
        if max_levels is not None and _as_int(max_levels, "max_levels") < 0:
            raise ValueError("max_levels must be non-negative")
        return [(k, lvl.total_quantity, lvl.order_count)
                for k, lvl in itertools.islice(self._asks.items(), max_levels)]

    def queue_ahead(self, order_id):
        node = self._orders_by_id.get(_as_int(order_id, "order_id"))
        if node is None:
            raise KeyError(f"order {order_id} not found")
        lvl = (self._bids if node.order.side == "buy" else self._asks)[
            -node.order.price if node.order.side == "buy" else node.order.price]
        ahead = 0
        cur = lvl.head
        while cur is not node:
            ahead += cur.order.quantity
            cur = cur.next
        return ahead

    def clear_events(self):
        self.events.clear()

    # --------------------------------------------------------------- commands

    def submit(self, order):
        order = _copy(order)        # own copy: the caller's Order is never mutated
        if order.quantity <= 0:
            self._reject(order, "non_positive_quantity", "quantity must be positive")
        if order.order_id in self._orders_by_id:
            self._reject(order, "duplicate_order_id",
                         f"duplicate order_id: {order.order_id}")
        if order.order_type == "limit" and order.price <= 0:
            self._reject(order, "non_positive_price", "limit price must be positive")
        if order.post_only and self._would_take(order):
            self._log_reject(order, "post_only_would_take")
            return []

        self.events.append({"type": "submit", "order_id": order.order_id,
                            "side": order.side, "price": order.price,
                            "quantity": order.quantity,
                            "order_type": order.order_type,
                            "timestamp": order.timestamp})

        if order.order_type == "market":
            trades = self._match(order)
            self._expire(order, "market")
            return trades

        if order.tif == "fok" and not self._can_fully_fill(order):
            self._expire(order, "fok")
            return []

        trades = self._match(order)

        # Only GTC remainders rest; IOC and FOK leftovers expire.
        if order.quantity > 0 and order.tif == "gtc":
            self._rest_order(order)
        else:
            self._expire(order, order.tif)
        return trades

    def cancel(self, order_id):
        return self._cancel(_as_int(order_id, "order_id"), "cancel")

    def modify_reduce(self, order_id, new_quantity):
        order_id = _as_int(order_id, "order_id")
        new_quantity = _as_int(new_quantity, "new_quantity")
        if new_quantity <= 0:
            raise ValueError("new_quantity must be positive")
        node = self._orders_by_id.get(order_id)
        if node is None:
            raise KeyError(f"order {order_id} not found")
        if new_quantity > node.order.quantity:
            raise ValueError("modify_reduce cannot increase quantity "
                             "(use cancel + new submit)")
        delta = node.order.quantity - new_quantity
        node.order.quantity = new_quantity
        side = node.order.side
        price = node.order.price
        book = self._bids if side == "buy" else self._asks
        key = -price if side == "buy" else price
        book[key].total_quantity -= delta
        self.events.append({"type": "modify_reduce", "order_id": order_id,
                            "new_quantity": new_quantity})

    def _cancel(self, order_id, event_type):
        node = self._orders_by_id.pop(order_id, None)
        if node is None:
            self.events.append({"type": "cancel_reject", "order_id": order_id})
            return False
        price = node.order.price
        side = node.order.side
        book = self._bids if side == "buy" else self._asks
        key = -price if side == "buy" else price
        level = book[key]
        level.remove(node)
        if level.is_empty:
            del book[key]
        self.events.append({"type": event_type, "order_id": order_id})
        return True

    # ------------------------------------------------------------ reporting

    def _log_reject(self, order, reason):
        self.events.append({"type": "reject", "order_id": order.order_id,
                            "reason": reason})

    def _reject(self, order, reason, message):
        self._log_reject(order, reason)
        raise ValueError(message)

    def _expire(self, order, reason):
        """Log the unfilled quantity an IOC / FOK / market order drops, if any."""
        if order.quantity > 0:
            self.events.append({"type": "expire", "order_id": order.order_id,
                                "quantity": order.quantity, "reason": reason})

    # --------------------------------------------------------------- matching

    def _would_take(self, order):
        """Would this limit order trade on arrival? (post-only check)"""
        if order.side == "buy":
            return bool(self._asks) and self.best_ask() <= order.price
        return bool(self._bids) and self.best_bid() >= order.price

    def _can_fully_fill(self, order):
        """FOK pre-check: count only liquidity the order would actually take.

        Under STP the aggressor's own resting orders are not fillable:
        cancel_oldest skips past them, the other modes stop matching there.
        """
        remaining = order.quantity
        stp_active = self.stp_mode != "none" and order.trader_id != 0
        book = self._asks if order.side == "buy" else self._bids
        for key, level in book.items():
            level_price = key if order.side == "buy" else -key
            if order.order_type == "limit":
                if order.side == "buy" and level_price > order.price:
                    return False
                if order.side == "sell" and level_price < order.price:
                    return False
            if not stp_active:
                if level.total_quantity >= remaining:
                    return True
                remaining -= level.total_quantity
                continue
            node = level.head
            while node is not None:
                if node.order.trader_id == order.trader_id:
                    if self.stp_mode != "cancel_oldest":
                        return False
                elif node.order.quantity >= remaining:
                    return True
                else:
                    remaining -= node.order.quantity
                node = node.next
        return False

    def _match(self, order):
        trades = []
        opposite = self._asks if order.side == "buy" else self._bids

        while order.quantity > 0 and opposite:
            key, level = opposite.peekitem(0)
            level_price = key if order.side == "buy" else -key

            if order.order_type == "limit":
                if order.side == "buy" and level_price > order.price:
                    break
                if order.side == "sell" and level_price < order.price:
                    break

            head = level.head
            if (self.stp_mode != "none"
                    and head.order.trader_id == order.trader_id
                    and order.trader_id != 0):
                if not self._handle_stp(order, head):
                    return trades
                continue

            fill_qty = min(order.quantity, head.order.quantity)
            trade = Trade(
                trade_id=self._next_trade_id,
                price=level_price,
                quantity=fill_qty,
                aggressor_order_id=order.order_id,
                aggressor_trader_id=order.trader_id,
                aggressor_side=order.side,
                passive_order_id=head.order.order_id,
                passive_trader_id=head.order.trader_id,
                timestamp=order.timestamp,
            )
            self._next_trade_id += 1
            trades.append(trade)
            self.events.append({"type": "trade",
                                "trade_id": trade.trade_id,
                                "price": trade.price,
                                "quantity": trade.quantity,
                                "aggressor_order_id": trade.aggressor_order_id,
                                "passive_order_id": trade.passive_order_id,
                                "aggressor_side": trade.aggressor_side,
                                "passive_trader_id": trade.passive_trader_id,
                                "aggressor_trader_id": trade.aggressor_trader_id})

            order.quantity -= fill_qty
            if fill_qty == head.order.quantity:
                level.total_quantity -= fill_qty
                head.order.quantity = 0
                self._orders_by_id.pop(head.order.order_id, None)
                level.remove(head)
                if level.is_empty:
                    del opposite[key]
            else:
                head.order.quantity -= fill_qty
                level.total_quantity -= fill_qty
        return trades

    def _handle_stp(self, order, head):
        resting_oid = head.order.order_id
        if self.stp_mode == "cancel_newest":
            self.events.append({"type": "stp_cancel_aggressor",
                                "order_id": order.order_id})
            order.quantity = 0
            return False
        if self.stp_mode == "cancel_oldest":
            self._cancel(resting_oid, "stp_cancel_resting")
            return True
        self._cancel(resting_oid, "stp_cancel_resting")
        self.events.append({"type": "stp_cancel_aggressor",
                            "order_id": order.order_id})
        order.quantity = 0
        return False

    def _rest_order(self, order):
        key = -order.price if order.side == "buy" else order.price
        book = self._bids if order.side == "buy" else self._asks
        level = book.get(key)
        if level is None:
            level = PriceLevel()
            book[key] = level
        node = OrderNode(order)
        level.push_back(node)
        self._orders_by_id[order.order_id] = node
        self.events.append({"type": "rest", "order_id": order.order_id,
                            "side": order.side, "price": order.price,
                            "quantity": order.quantity})

    def assert_invariants(self):
        b = self.best_bid()
        a = self.best_ask()
        if b is not None and a is not None:
            assert b < a, f"book crossed: bid={b}, ask={a}"
        for oid, node in self._orders_by_id.items():
            assert node.order.order_id == oid
            book = self._bids if node.order.side == "buy" else self._asks
            key = -node.order.price if node.order.side == "buy" else node.order.price
            assert key in book, f"order {oid} has no price level"
        for level in list(self._bids.values()) + list(self._asks.values()):
            walk_total = 0
            walk_count = 0
            n = level.head
            while n is not None:
                walk_total += n.order.quantity
                walk_count += 1
                n = n.next
            assert walk_total == level.total_quantity, \
                f"level total_quantity mismatch: {walk_total} != {level.total_quantity}"
            assert walk_count == level.order_count, \
                f"level order_count mismatch: {walk_count} != {level.order_count}"
