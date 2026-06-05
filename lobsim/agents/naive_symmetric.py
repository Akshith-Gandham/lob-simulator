from __future__ import annotations

from dataclasses import dataclass

from lobsim.agents.base import MarketMakerBase, Quote


@dataclass
class NaiveSymmetricMM(MarketMakerBase):
    half_spread_ticks: int = 2
    quote_size: int = 1

    def quote(self, *, mid_tick: float, t: float, tick_size: float) -> Quote:
        del t, tick_size
        m = int(round(mid_tick))
        return Quote(
            bid_tick=m - self.half_spread_ticks,
            ask_tick=m + self.half_spread_ticks,
            bid_qty=self.quote_size,
            ask_qty=self.quote_size,
        )


__all__ = ["NaiveSymmetricMM"]
