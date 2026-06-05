from __future__ import annotations

import math

import numpy as np
import pytest

from lobsim.price_process import (
    GeometricBrownianMotion,
    JumpDiffusion,
    OrnsteinUhlenbeck,
)


def test_gbm_zero_vol_is_constant():
    rng = np.random.default_rng(0)
    gbm = GeometricBrownianMotion(mu=0.0, sigma=0.0, price=100.0, rng=rng)
    for _ in range(100):
        assert gbm.step(0.01) == pytest.approx(100.0)


def test_gbm_log_return_std_matches():
    rng = np.random.default_rng(1)
    sigma, dt, n = 0.05, 1.0, 20_000
    gbm = GeometricBrownianMotion(mu=0.0, sigma=sigma, price=100.0, rng=rng)
    logs = []
    prev = gbm.price
    for _ in range(n):
        p = gbm.step(dt)
        logs.append(math.log(p / prev))
        prev = p
    arr = np.asarray(logs)
    assert abs(arr.std() - sigma * math.sqrt(dt)) < 0.005


def test_ou_reverts_to_mean():
    rng = np.random.default_rng(2)
    ou = OrnsteinUhlenbeck(theta=2.0, mean=100.0, sigma=0.05,
                            price=120.0, rng=rng)
    final = [ou.step(0.01) for _ in range(20_000)][-1000:]
    assert abs(np.mean(final) - 100.0) < 1.0


def test_jump_diffusion_zero_amplitude_unchanged():
    rng = np.random.default_rng(3)
    jd = JumpDiffusion(mu=0.0, sigma=1e-6, jump_intensity=5.0,
                       jump_mean=0.0, jump_std=0.0, price=100.0, rng=rng)
    for _ in range(50):
        assert jd.step(0.01) == pytest.approx(100.0, rel=1e-3)
