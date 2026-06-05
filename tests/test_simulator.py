from __future__ import annotations

import numpy as np

from lobsim.simulator import OrderFlowSimulator


def test_poisson_rate_matches():
    rng = np.random.default_rng(0)
    sim = OrderFlowSimulator(rng=rng, tick_size=0.01, arrival_rate=20.0)
    n = 5000
    for _ in range(n):
        sim.next_order(100.0, 100.0)
    avg_dt = sim._clock / n
    assert abs(avg_dt - 1.0 / 20.0) < 0.005


def test_informed_fraction_matches():
    rng = np.random.default_rng(1)
    sim = OrderFlowSimulator(rng=rng, tick_size=0.01,
                              informed_fraction=0.3)
    n = 5000
    n_inf = sum(sim.next_order(100.0, 100.0).is_informed for _ in range(n))
    assert abs(n_inf / n - 0.3) < 0.03


def test_informed_direction_follows_signal():
    rng = np.random.default_rng(2)
    sim = OrderFlowSimulator(rng=rng, tick_size=0.01,
                              informed_fraction=1.0)
    for _ in range(100):
        assert sim.next_order(true_price=101.0, mid_price=100.0).side == "buy"
    for _ in range(100):
        assert sim.next_order(true_price=99.0, mid_price=100.0).side == "sell"


def test_seed_determinism():
    s1 = OrderFlowSimulator(rng=np.random.default_rng(42), tick_size=0.01)
    s2 = OrderFlowSimulator(rng=np.random.default_rng(42), tick_size=0.01)
    a = [s1.next_order(100.0, 100.0) for _ in range(50)]
    b = [s2.next_order(100.0, 100.0) for _ in range(50)]
    for x, y in zip(a, b):
        assert x.side == y.side
        assert x.price_tick == y.price_tick
        assert x.quantity == y.quantity
        assert x.is_informed == y.is_informed
