from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Side = Literal["buy", "sell"]


@dataclass
class IncomingOrder:
    """One arriving order. Order ids are assigned by the venue, not the flow."""

    side: Side
    price_tick: int
    quantity: int
    is_informed: bool
    is_aggressive: bool
    arrival_time: float


@dataclass
class OrderFlowSimulator:
    rng: np.random.Generator
    tick_size: float
    arrival_rate: float = 10.0
    informed_fraction: float = 0.2
    mean_size: float = 10.0
    aggressive_fraction: float = 0.4
    spread_offset_dist: tuple[float, ...] = (0.5, 0.3, 0.2)
    _clock: float = field(default=0.0)
    _offset_cdf: list[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Same cdf Generator.choice(p=...) builds internally, computed once.
        weights = np.asarray(self.spread_offset_dist, dtype=float)
        cdf = (weights / weights.sum()).cumsum()
        cdf /= cdf[-1]
        self._offset_cdf = cdf.tolist()

    def reset(self, clock: float = 0.0) -> None:
        self._clock = clock

    def _draw_offset_ticks(self) -> int:
        # Equivalent to rng.choice(n, p=weights): one uniform draw, then
        # searchsorted(side="right") on the cdf. Same stream, same result.
        return bisect_right(self._offset_cdf, self.rng.random())

    def next_order(self, true_price: float, mid_price: float) -> IncomingOrder:
        dt = float(self.rng.exponential(1.0 / self.arrival_rate))
        self._clock += dt

        is_informed = bool(self.rng.random() < self.informed_fraction)
        if is_informed:
            if true_price > mid_price:
                side: Side = "buy"
            elif true_price < mid_price:
                side = "sell"
            else:
                side = "buy" if self.rng.random() < 0.5 else "sell"
        else:
            side = "buy" if self.rng.random() < 0.5 else "sell"

        is_aggressive = bool(self.rng.random() < self.aggressive_fraction)
        true_tick = int(round(true_price / self.tick_size))
        mid_tick = int(round(mid_price / self.tick_size))
        offset = self._draw_offset_ticks()

        ref_tick = true_tick if is_informed else mid_tick

        if is_aggressive:
            price_tick = ref_tick + offset + 1 if side == "buy" else ref_tick - offset - 1
        else:
            price_tick = ref_tick - offset if side == "buy" else ref_tick + offset

        qty = int(self.rng.exponential(self.mean_size)) + 1

        return IncomingOrder(
            side=side,
            price_tick=price_tick,
            quantity=qty,
            is_informed=is_informed,
            is_aggressive=is_aggressive,
            arrival_time=self._clock,
        )


__all__ = ["IncomingOrder", "OrderFlowSimulator"]
