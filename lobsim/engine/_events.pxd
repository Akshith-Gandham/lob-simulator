"""Event log entries: flat structs while recording, dicts only when read."""

from lobsim.engine._structs cimport (
    BUY, LIMIT, i64, OrderType, Side, order_type_name, side_name,
)


cdef enum EventKind:
    EV_SUBMIT
    EV_REST
    EV_TRADE
    EV_CANCEL
    EV_MODIFY_REDUCE
    EV_STP_CANCEL_AGGRESSOR
    EV_STP_CANCEL_RESTING
    EV_REJECT           # order never entered the book
    EV_EXPIRE           # unfilled IOC / FOK / market quantity dropped
    EV_CANCEL_REJECT    # cancel of an id that is not on the book


cdef enum Reason:
    R_NONE
    R_NON_POSITIVE_QUANTITY
    R_DUPLICATE_ORDER_ID
    R_NON_POSITIVE_PRICE
    R_POST_ONLY_WOULD_TAKE
    R_IOC
    R_FOK
    R_MARKET


cdef inline str reason_name(Reason reason):
    if reason == R_NON_POSITIVE_QUANTITY:
        return "non_positive_quantity"
    if reason == R_DUPLICATE_ORDER_ID:
        return "duplicate_order_id"
    if reason == R_NON_POSITIVE_PRICE:
        return "non_positive_price"
    if reason == R_POST_ONLY_WOULD_TAKE:
        return "post_only_would_take"
    if reason == R_IOC:
        return "ioc"
    if reason == R_FOK:
        return "fok"
    if reason == R_MARKET:
        return "market"
    return "none"


# One record shape for every kind; fields a kind does not use stay zero.
# For trades, order_id / side / trader_id describe the aggressor.
cdef struct Event:
    EventKind kind
    Reason reason
    Side side
    OrderType order_type
    i64 order_id
    i64 trader_id
    i64 price
    i64 quantity
    i64 timestamp
    i64 trade_id
    i64 passive_order_id
    i64 passive_trader_id


cdef inline Event new_event(EventKind kind, i64 order_id) noexcept nogil:
    cdef Event e
    e.kind = kind
    e.reason = R_NONE
    e.side = BUY
    e.order_type = LIMIT
    e.order_id = order_id
    e.trader_id = 0
    e.price = 0
    e.quantity = 0
    e.timestamp = 0
    e.trade_id = 0
    e.passive_order_id = 0
    e.passive_trader_id = 0
    return e


cdef inline dict event_to_dict(Event* e):
    if e.kind == EV_SUBMIT:
        return {"type": "submit", "order_id": e.order_id,
                "side": side_name(e.side), "price": e.price,
                "quantity": e.quantity,
                "order_type": order_type_name(e.order_type),
                "timestamp": e.timestamp}
    if e.kind == EV_REST:
        return {"type": "rest", "order_id": e.order_id,
                "side": side_name(e.side), "price": e.price,
                "quantity": e.quantity}
    if e.kind == EV_TRADE:
        return {"type": "trade", "trade_id": e.trade_id,
                "price": e.price, "quantity": e.quantity,
                "aggressor_order_id": e.order_id,
                "passive_order_id": e.passive_order_id,
                "aggressor_side": side_name(e.side),
                "passive_trader_id": e.passive_trader_id,
                "aggressor_trader_id": e.trader_id}
    if e.kind == EV_CANCEL:
        return {"type": "cancel", "order_id": e.order_id}
    if e.kind == EV_MODIFY_REDUCE:
        return {"type": "modify_reduce", "order_id": e.order_id,
                "new_quantity": e.quantity}
    if e.kind == EV_REJECT:
        return {"type": "reject", "order_id": e.order_id,
                "reason": reason_name(e.reason)}
    if e.kind == EV_EXPIRE:
        return {"type": "expire", "order_id": e.order_id,
                "quantity": e.quantity, "reason": reason_name(e.reason)}
    if e.kind == EV_CANCEL_REJECT:
        return {"type": "cancel_reject", "order_id": e.order_id}
    if e.kind == EV_STP_CANCEL_RESTING:
        return {"type": "stp_cancel_resting", "order_id": e.order_id}
    return {"type": "stp_cancel_aggressor", "order_id": e.order_id}
