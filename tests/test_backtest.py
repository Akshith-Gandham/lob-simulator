from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from lobsim.backtest import make_agent, run_backtest
from lobsim.config import BacktestConfig


def test_smoke_a_s():
    cfg = BacktestConfig(n_steps=2000, seed=42)
    r = run_backtest(cfg)
    assert len(r.pnl_history) == 2000
    assert math.isfinite(r.final_pnl)
    assert r.n_mm_fills > 0


def test_smoke_naive():
    cfg = BacktestConfig(
        n_steps=2000, seed=1,
        agent={"kind": "naive_symmetric", "half_spread_ticks": 2},
    )
    r = run_backtest(cfg)
    assert len(r.pnl_history) == 2000
    assert r.n_mm_fills > 0


def test_same_seed_deterministic():
    cfg = BacktestConfig(n_steps=500, seed=999)
    a = run_backtest(cfg)
    b = run_backtest(cfg)
    assert a.pnl_history == b.pnl_history
    assert a.inventory_history == b.inventory_history
    assert a.n_trades == b.n_trades
    assert a.n_mm_fills == b.n_mm_fills


def test_different_seeds_diverge():
    a = run_backtest(BacktestConfig(n_steps=500, seed=1))
    b = run_backtest(BacktestConfig(n_steps=500, seed=2))
    assert a.pnl_history != b.pnl_history


def test_agent_horizon_defaults_to_run_length():
    cfg = BacktestConfig(n_steps=2000, dt=0.001)
    assert cfg.agent_T == pytest.approx(2.0)
    assert make_agent(cfg).T == pytest.approx(2.0)


def test_agent_horizon_shorter_than_run_rejected():
    with pytest.raises(ValidationError):
        BacktestConfig(n_steps=2000, dt=0.001, agent={"T": 1.0})
