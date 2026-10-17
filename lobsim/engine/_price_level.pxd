"""A price level: FIFO queue of resting orders with O(1) append and unlink."""

from libc.stdlib cimport malloc

from lobsim.engine._structs cimport i64, PriceLevel, RestingOrder


cdef inline PriceLevel* new_level(i64 price) noexcept nogil:
    """Allocate an empty level; NULL if out of memory."""
    cdef PriceLevel* lvl = <PriceLevel*>malloc(sizeof(PriceLevel))
    if lvl != NULL:
        lvl.price = price
        lvl.total_quantity = 0
        lvl.order_count = 0
        lvl.head = NULL
        lvl.tail = NULL
    return lvl


cdef inline bint is_empty(PriceLevel* lvl) noexcept nogil:
    return lvl.head == NULL


cdef inline void push_back(PriceLevel* lvl, RestingOrder* order) noexcept nogil:
    """Queue ``order`` behind everything already at this price."""
    order.level = lvl
    order.next = NULL
    order.prev = lvl.tail
    if lvl.tail == NULL:
        lvl.head = order
    else:
        lvl.tail.next = order
    lvl.tail = order
    lvl.total_quantity += order.quantity
    lvl.order_count += 1


cdef inline void unlink(PriceLevel* lvl, RestingOrder* order) noexcept nogil:
    """Remove ``order`` from the queue without disturbing the others' priority."""
    if order.prev == NULL:
        lvl.head = order.next
    else:
        order.prev.next = order.next
    if order.next == NULL:
        lvl.tail = order.prev
    else:
        order.next.prev = order.prev
    lvl.total_quantity -= order.quantity
    lvl.order_count -= 1
