# cython: language_level=3

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from sortedcontainers import SortedDict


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

    def __post_init__(self) -> None:
        if self.side not in ("buy", "sell"):
            raise ValueError(f"invalid side: {self.side!r}")
        if self.order_type not in ("limit", "market"):
            raise ValueError(f"invalid order_type: {self.order_type!r}")
        if self.tif not in ("gtc", "ioc", "fok"):
            raise ValueError(f"invalid tif: {self.tif!r}")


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


cdef class OrderNode:
    cdef public object order
    cdef public OrderNode prev
    cdef public OrderNode next

    def __cinit__(self, order):
        self.order = order
        self.prev = None
        self.next = None


cdef class PriceLevel:
    cdef public OrderNode head
    cdef public OrderNode tail
    cdef public long total_quantity
    cdef public long order_count

    def __cinit__(self):
        self.head = None
        self.tail = None
        self.total_quantity = 0
        self.order_count = 0

    cpdef push_back(self, OrderNode node):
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

    cpdef remove(self, OrderNode node):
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


cdef class LimitOrderBook:
    cdef public object _bids
    cdef public object _asks
    cdef public dict _orders_by_id
    cdef public list events
    cdef public long _next_trade_id
    cdef public str stp_mode

    def __init__(self, str stp_mode = "none"):
        if stp_mode not in ("none", "cancel_newest", "cancel_oldest", "cancel_both"):
            raise ValueError(f"invalid stp_mode: {stp_mode!r}")
        self._bids = SortedDict()
        self._asks = SortedDict()
        self._orders_by_id = {}
        self.events = []
        self._next_trade_id = 0
        self.stp_mode = stp_mode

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

    def depth(self, str side, int price):
        book = self._bids if side == "buy" else self._asks
        key = -price if side == "buy" else price
        level = book.get(key)
        return level.total_quantity if level is not None else 0

    def total_depth(self, str side):
        book = self._bids if side == "buy" else self._asks
        return sum(lvl.total_quantity for lvl in book.values())

    def order_count(self):
        return len(self._orders_by_id)

    def contains(self, int order_id):
        return order_id in self._orders_by_id

    def bid_levels(self):
        return [(-k, lvl.total_quantity, lvl.order_count)
                for k, lvl in self._bids.items()]

    def ask_levels(self):
        return [(k, lvl.total_quantity, lvl.order_count)
                for k, lvl in self._asks.items()]

    def submit(self, order):
        if order.quantity <= 0:
            raise ValueError("quantity must be positive")
        if order.order_id in self._orders_by_id:
            raise ValueError(f"duplicate order_id: {order.order_id}")

        self.events.append({"type": "submit", "order_id": order.order_id,
                            "side": order.side, "price": order.price,
                            "quantity": order.quantity,
                            "order_type": order.order_type,
                            "timestamp": order.timestamp})

        if order.order_type == "market":
            return self._handle_market(order)
        else:
            return self._handle_limit(order)

    def cancel(self, int order_id):
        cdef int price
        cdef int key
        cdef str side
        node = self._orders_by_id.pop(order_id, None)
        if node is None:
            return False
        price = node.order.price
        side = node.order.side
        book = self._bids if side == "buy" else self._asks
        key = -price if side == "buy" else price
        level = book[key]
        level.remove(node)
        if level.is_empty:
            del book[key]
        self.events.append({"type": "cancel", "order_id": order_id})
        return True

    def modify_reduce(self, int order_id, int new_quantity):
        cdef int delta
        cdef int price
        cdef int key
        cdef str side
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

    def _handle_limit(self, order):
        if order.tif == "fok" and not self._can_fully_fill(order):
            return []

        trades = self._match(order)

        if order.quantity > 0:
            if order.tif == "ioc":
                pass
            else:
                self._rest_order(order)
        return trades

    def _handle_market(self, order):
        opposite_empty = (not self._asks) if order.side == "buy" else (not self._bids)
        if opposite_empty:
            return []
        return self._match(order)

    def _can_fully_fill(self, order):
        cdef long remaining = order.quantity
        book = self._asks if order.side == "buy" else self._bids
        for key, level in book.items():
            level_price = key if order.side == "buy" else -key
            if order.order_type == "limit":
                if order.side == "buy" and level_price > order.price:
                    return False
                if order.side == "sell" and level_price < order.price:
                    return False
            if level.total_quantity >= remaining:
                return True
            remaining -= level.total_quantity
        return False

    def _match(self, order):
        cdef int fill_qty
        cdef int level_price
        cdef list trades = []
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

    def _handle_stp(self, order, OrderNode head):
        cdef int resting_oid = head.order.order_id
        if self.stp_mode == "cancel_newest":
            self.events.append({"type": "stp_cancel_aggressor",
                                "order_id": order.order_id})
            order.quantity = 0
            return False
        if self.stp_mode == "cancel_oldest":
            self.cancel(resting_oid)
            return True
        self.cancel(resting_oid)
        self.events.append({"type": "stp_cancel_aggressor",
                            "order_id": order.order_id})
        order.quantity = 0
        return False

    def _rest_order(self, order):
        cdef int key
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
