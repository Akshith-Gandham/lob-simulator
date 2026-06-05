from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field


@dataclass
class RollingVolatility:
    window: int = 1000
    _log_returns: deque[float] = field(default_factory=deque)
    _last_price: float | None = None

    def update(self, price: float) -> float | None:
        if price <= 0:
            return None
        if self._last_price is None:
            self._last_price = price
            return None
        log_return = math.log(price / self._last_price)
        self._last_price = price
        self._log_returns.append(log_return)
        while len(self._log_returns) > self.window:
            self._log_returns.popleft()
        return self.estimate()

    def estimate(self) -> float | None:
        n = len(self._log_returns)
        if n < 2:
            return None
        m = sum(self._log_returns) / n
        var = sum((x - m) ** 2 for x in self._log_returns) / (n - 1)
        return math.sqrt(max(var, 0.0))


__all__ = ["RollingVolatility"]
