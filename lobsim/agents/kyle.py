from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def kyle_lambda(sigma_v: float, sigma_u: float) -> float:
    if sigma_u <= 0:
        raise ValueError("sigma_u must be positive")
    return sigma_v / (2.0 * sigma_u)


def kyle_beta(sigma_v: float, sigma_u: float) -> float:
    if sigma_v <= 0:
        raise ValueError("sigma_v must be positive")
    return sigma_u / sigma_v


@dataclass
class KyleInformedTrader:
    sigma_v: float
    sigma_u: float
    rng: np.random.Generator

    @property
    def beta(self) -> float:
        return kyle_beta(self.sigma_v, self.sigma_u)

    @property
    def lam(self) -> float:
        return kyle_lambda(self.sigma_v, self.sigma_u)

    def next_order(self, true_price: float, mid_price: float) -> float:
        return self.beta * (true_price - mid_price)


__all__ = ["KyleInformedTrader", "kyle_beta", "kyle_lambda"]
