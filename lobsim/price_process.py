from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class PriceProcess(ABC):
    price: float

    @abstractmethod
    def step(self, dt: float) -> float:
        ...


@dataclass
class GeometricBrownianMotion(PriceProcess):
    mu: float
    sigma: float
    price: float
    rng: np.random.Generator

    def step(self, dt: float) -> float:
        z = self.rng.standard_normal()
        drift = (self.mu - 0.5 * self.sigma ** 2) * dt
        diffusion = self.sigma * math.sqrt(dt) * z
        self.price *= math.exp(drift + diffusion)
        return self.price


@dataclass
class OrnsteinUhlenbeck(PriceProcess):
    theta: float
    mean: float
    sigma: float
    price: float
    rng: np.random.Generator

    def step(self, dt: float) -> float:
        z = self.rng.standard_normal()
        self.price += (
            self.theta * (self.mean - self.price) * dt
            + self.sigma * math.sqrt(dt) * z
        )
        return self.price


@dataclass
class JumpDiffusion(PriceProcess):
    mu: float
    sigma: float
    jump_intensity: float
    jump_mean: float
    jump_std: float
    price: float
    rng: np.random.Generator

    def step(self, dt: float) -> float:
        z = self.rng.standard_normal()
        drift = (self.mu - 0.5 * self.sigma ** 2) * dt
        diffusion = self.sigma * math.sqrt(dt) * z
        n_jumps = int(self.rng.poisson(self.jump_intensity * dt))
        jump_total = 0.0
        if n_jumps > 0:
            jump_total = float(
                self.rng.normal(self.jump_mean, self.jump_std, size=n_jumps).sum()
            )
        self.price *= math.exp(drift + diffusion + jump_total)
        return self.price


__all__ = [
    "GeometricBrownianMotion",
    "JumpDiffusion",
    "OrnsteinUhlenbeck",
    "PriceProcess",
]
