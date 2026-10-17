"""C-level vocabulary of the engine: enums, book structs, and their names."""

from libcpp.map cimport map as cmap

ctypedef long long i64


cdef enum Side:
    BUY
    SELL

cdef enum OrderType:
    LIMIT
    MARKET

cdef enum TimeInForce:
    GTC
    IOC
    FOK

cdef enum StpMode:
    STP_NONE
    STP_CANCEL_NEWEST
    STP_CANCEL_OLDEST
    STP_CANCEL_BOTH


cdef struct PriceLevel


cdef struct RestingOrder:
    i64 order_id
    i64 trader_id
    i64 price
    i64 quantity
    Side side
    RestingOrder* prev
    RestingOrder* next
    PriceLevel* level


cdef struct PriceLevel:
    i64 price
    i64 total_quantity
    i64 order_count
    RestingOrder* head      # oldest, matched first
    RestingOrder* tail      # newest


# One side of the book, best level first: bids are keyed at -price and asks at
# +price, so begin() is the best level on either side.
ctypedef cmap[i64, PriceLevel*] Ladder


cdef inline i64 ladder_key(Side side, i64 price) noexcept nogil:
    return -price if side == BUY else price


cdef inline Side opposite(Side side) noexcept nogil:
    return SELL if side == BUY else BUY


cdef inline str side_name(Side side):
    return "buy" if side == BUY else "sell"


cdef inline str order_type_name(OrderType order_type):
    return "limit" if order_type == LIMIT else "market"
