from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PnLTracker:
    inventory: int = 0
    cash: float = 0.0
    realized: float = 0.0
    fees_paid: float = 0.0
    _avg_cost: float = 0.0
    history: list[tuple[float, float, int]] = field(default_factory=list)

    def record_fill(self, *, side: str, price: float, quantity: int,
                    fee: float = 0.0) -> None:
        """Book a fill; ``fee`` is charged to cash (negative = rebate)."""
        signed_qty = quantity if side == "buy" else -quantity
        new_inv = self.inventory + signed_qty

        if self.inventory == 0:
            self._avg_cost = price
        elif (self.inventory > 0) == (signed_qty > 0):
            total = self._avg_cost * abs(self.inventory) + price * quantity
            self._avg_cost = total / (abs(self.inventory) + quantity)
        else:
            closed = min(abs(self.inventory), quantity)
            per_unit = (price - self._avg_cost) if self.inventory > 0 \
                else (self._avg_cost - price)
            self.realized += per_unit * closed
            if abs(signed_qty) > abs(self.inventory):
                self._avg_cost = price

        self.cash += (-price * quantity) if side == "buy" else (price * quantity)
        self.cash -= fee
        self.fees_paid += fee
        self.inventory = new_inv

    def mark_to_market(self, mid_price: float) -> float:
        return self.cash + self.inventory * mid_price

    def snapshot(self, t: float, mid_price: float) -> None:
        self.history.append((t, self.mark_to_market(mid_price), self.inventory))


__all__ = ["PnLTracker"]
