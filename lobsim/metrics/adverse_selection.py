from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean


@dataclass
class FillRecord:
    t: float
    mm_side: str
    fill_price: float
    quantity: int
    counterparty_informed: bool


@dataclass
class AdverseSelectionAnalyzer:
    horizons: tuple[int, ...] = (10, 100, 1000)
    fills: list[FillRecord] = field(default_factory=list)
    mid_series: list[float] = field(default_factory=list)
    fill_idx_in_series: list[int] = field(default_factory=list)

    def record_mid(self, mid_price: float) -> int:
        self.mid_series.append(mid_price)
        return len(self.mid_series) - 1

    def record_fill(
        self,
        *,
        idx_in_series: int,
        t: float,
        mm_side: str,
        fill_price: float,
        quantity: int,
        counterparty_informed: bool,
    ) -> None:
        self.fills.append(FillRecord(
            t=t, mm_side=mm_side, fill_price=fill_price,
            quantity=quantity, counterparty_informed=counterparty_informed,
        ))
        self.fill_idx_in_series.append(idx_in_series)

    def cost_at_horizon(self, fill_index: int, horizon: int) -> float | None:
        idx = self.fill_idx_in_series[fill_index]
        target = idx + horizon
        if target >= len(self.mid_series):
            return None
        fill = self.fills[fill_index]
        future_mid = self.mid_series[target]
        sign = 1.0 if fill.mm_side == "buy" else -1.0
        return -sign * (future_mid - fill.fill_price) * fill.quantity

    def aggregate(self) -> dict[str, dict[int, float]]:
        out: dict[str, dict[int, float]] = {"informed": {}, "uninformed": {}, "all": {}}
        for h in self.horizons:
            buckets: dict[str, list[float]] = {
                "informed": [], "uninformed": [], "all": []
            }
            for i, fill in enumerate(self.fills):
                c = self.cost_at_horizon(i, h)
                if c is None:
                    continue
                bucket = "informed" if fill.counterparty_informed else "uninformed"
                buckets[bucket].append(c)
                buckets["all"].append(c)
            for k, vs in buckets.items():
                out[k][h] = mean(vs) if vs else 0.0
        return out


__all__ = ["AdverseSelectionAnalyzer", "FillRecord"]
