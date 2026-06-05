from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, PositiveFloat, PositiveInt


class PriceProcessConfig(BaseModel):
    kind: Literal["gbm", "ou", "jump"] = "gbm"
    mu: float = 0.0
    sigma: PositiveFloat = 0.02
    theta: float = 0.5
    mean: float = 100.0
    jump_intensity: float = 0.0
    jump_mean: float = 0.0
    jump_std: float = 0.0
    initial_price: PositiveFloat = 100.0


class FlowConfig(BaseModel):
    arrival_rate: PositiveFloat = 10.0
    informed_fraction: float = Field(default=0.2, ge=0.0, le=1.0)
    mean_size: PositiveFloat = 10.0
    aggressive_fraction: float = Field(default=0.4, ge=0.0, le=1.0)


class AgentConfig(BaseModel):
    kind: Literal["avellaneda_stoikov", "naive_symmetric"] = "avellaneda_stoikov"
    gamma: PositiveFloat = 0.1
    sigma: PositiveFloat = 0.02
    k: PositiveFloat = 100.0
    T: PositiveFloat = 1.0
    quote_size: PositiveInt = 1
    half_spread_ticks: PositiveInt = 2
    min_half_spread_ticks: PositiveInt = 1


class BacktestConfig(BaseModel):
    tick_size: PositiveFloat = 0.01
    dt: PositiveFloat = 0.001
    n_steps: PositiveInt = 10_000
    seed: int = 42
    stp_mode: Literal["none", "cancel_newest", "cancel_oldest", "cancel_both"] = "none"
    mid_ema_alpha: float = Field(default=0.5, ge=0.0, lt=1.0)
    price_process: PriceProcessConfig = PriceProcessConfig()
    flow: FlowConfig = FlowConfig()
    agent: AgentConfig = AgentConfig()


__all__ = [
    "AgentConfig",
    "BacktestConfig",
    "FlowConfig",
    "PriceProcessConfig",
]
