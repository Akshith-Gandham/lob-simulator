from __future__ import annotations

import math
from dataclasses import dataclass

from lobsim.agents.base import MarketMakerBase, Quote


@dataclass
class AvellanedaStoikovMM(MarketMakerBase):
    gamma: float = 0.1
    sigma: float = 0.02
    k: float = 100.0
    T: float = 1.0
    epsilon: float = 1e-6
    quote_size: int = 1
    min_half_spread_ticks: int = 1

    def reservation_price(self, mid_price: float, t: float) -> float:
        ttm = max(self.T - t, self.epsilon)
        return mid_price - self.inventory * self.gamma * self.sigma ** 2 * ttm

    def optimal_spread(self, t: float) -> float:
        ttm = max(self.T - t, self.epsilon)
        return self.gamma * self.sigma ** 2 * ttm \
            + (2.0 / self.gamma) * math.log1p(self.gamma / self.k)

    def quote(self, *, mid_tick: float, t: float, tick_size: float) -> Quote:
        mid_price = mid_tick * tick_size
        r = self.reservation_price(mid_price, t)
        half = self.optimal_spread(t) / 2.0
        bid_tick = int(round((r - half) / tick_size))
        ask_tick = int(round((r + half) / tick_size))
        min_gap = 2 * self.min_half_spread_ticks
        if ask_tick - bid_tick < min_gap:
            mid_round = int(round(r / tick_size))
            bid_tick = mid_round - self.min_half_spread_ticks
            ask_tick = mid_round + self.min_half_spread_ticks
        return Quote(bid_tick, ask_tick, self.quote_size, self.quote_size)


__all__ = ["AvellanedaStoikovMM"]
