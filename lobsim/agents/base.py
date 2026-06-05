from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Quote:
    bid_tick: int
    ask_tick: int
    bid_qty: int
    ask_qty: int


@dataclass
class MarketMakerBase(ABC):
    inventory: int = 0
    cash: float = 0.0
    trader_id: int = 1

    @abstractmethod
    def quote(self, *, mid_tick: float, t: float, tick_size: float) -> Quote:
        ...

    def on_fill(self, *, side: str, price_tick: int, quantity: int,
                tick_size: float) -> None:
        price = price_tick * tick_size
        if side == "buy":
            self.inventory += quantity
            self.cash -= price * quantity
        elif side == "sell":
            self.inventory -= quantity
            self.cash += price * quantity
        else:
            raise ValueError(f"invalid fill side: {side}")

    def mark_to_market(self, mid_price: float) -> float:
        return self.cash + self.inventory * mid_price

    def reset(self) -> None:
        self.inventory = 0
        self.cash = 0.0


__all__ = ["MarketMakerBase", "Quote"]
