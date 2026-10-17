from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel, Field, NonNegativeInt, PositiveFloat, PositiveInt, model_validator,
)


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
    # A-S terminal horizon. None -> whole run (n_steps * dt).
    T: PositiveFloat | None = None
    quote_size: PositiveInt = 1
    half_spread_ticks: PositiveInt = 2
    min_half_spread_ticks: PositiveInt = 1
    # Quotes that would cross the book are rejected rather than taking liquidity.
    post_only: bool = True


class VenueConfig(BaseModel):
    """Exchange-side frictions. The defaults are a frictionless venue where the
    MM is alone on the book, sees fresh data and pays no fees."""

    # Fee per fill as basis points of notional; negative maker_fee_bps is a rebate.
    maker_fee_bps: float = 0.0
    taker_fee_bps: float = 0.0
    # Other liquidity providers: this many units rest at each of the
    # `background_levels` ticks either side of mid, queued ahead of the MM.
    background_depth: NonNegativeInt = 0
    background_levels: PositiveInt = 5
    # Steps between the MM computing a quote and it going live on the book.
    quote_latency_steps: NonNegativeInt = 0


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
    venue: VenueConfig = VenueConfig()

    @property
    def horizon(self) -> float:
        return self.n_steps * self.dt

    @property
    def agent_T(self) -> float:
        return self.agent.T if self.agent.T is not None else self.horizon

    @model_validator(mode="after")
    def _check_agent_horizon(self) -> "BacktestConfig":
        # Past T, A-S time-to-maturity is clamped to epsilon and the inventory
        # skew vanishes, so a T shorter than the run silently degrades the agent.
        if self.agent.T is not None and self.agent.T < self.horizon:
            raise ValueError(
                f"agent.T={self.agent.T} is shorter than the run horizon "
                f"n_steps*dt={self.horizon}; omit agent.T to use the run horizon"
            )
        return self


__all__ = [
    "AgentConfig",
    "BacktestConfig",
    "FlowConfig",
    "PriceProcessConfig",
    "VenueConfig",
]
