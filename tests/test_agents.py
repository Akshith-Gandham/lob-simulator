from __future__ import annotations

import math

import numpy as np
import pytest

from lobsim.agents.avellaneda_stoikov import AvellanedaStoikovMM
from lobsim.agents.kyle import KyleInformedTrader, kyle_beta, kyle_lambda
from lobsim.agents.naive_symmetric import NaiveSymmetricMM


def test_naive_quote_symmetric():
    mm = NaiveSymmetricMM(half_spread_ticks=3, quote_size=2)
    q = mm.quote(mid_tick=10000.0, t=0.0, tick_size=0.01)
    assert q.bid_tick == 9997 and q.ask_tick == 10003
    assert q.bid_qty == 2 and q.ask_qty == 2


def test_naive_configurable_spread():
    for hs in (1, 2, 5, 10):
        q = NaiveSymmetricMM(half_spread_ticks=hs).quote(
            mid_tick=100.0, t=0.0, tick_size=1.0,
        )
        assert q.ask_tick - q.bid_tick == 2 * hs


def test_as_reservation_no_inventory_equals_mid():
    mm = AvellanedaStoikovMM(gamma=0.1, sigma=0.02, k=100.0, T=1.0)
    assert mm.reservation_price(100.0, t=0.5) == pytest.approx(100.0)


def test_as_long_inventory_skews_down():
    mm = AvellanedaStoikovMM(gamma=0.1, sigma=0.02, k=100.0, T=1.0)
    mm.inventory = 10
    assert mm.reservation_price(100.0, 0.5) < 100.0


def test_as_short_inventory_skews_up():
    mm = AvellanedaStoikovMM(gamma=0.1, sigma=0.02, k=100.0, T=1.0)
    mm.inventory = -10
    assert mm.reservation_price(100.0, 0.5) > 100.0


def test_as_spread_formula_identity():
    g, s, k, T = 0.1, 0.02, 100.0, 1.0
    mm = AvellanedaStoikovMM(gamma=g, sigma=s, k=k, T=T)
    expected = g * s ** 2 * (T - 0.3) + (2.0 / g) * math.log1p(g / k)
    assert mm.optimal_spread(0.3) == pytest.approx(expected)


def test_as_spread_monotonic_in_gamma():
    a = AvellanedaStoikovMM(gamma=0.01, sigma=0.02, k=100.0, T=1.0).optimal_spread(0.0)
    b = AvellanedaStoikovMM(gamma=1.00, sigma=0.02, k=100.0, T=1.0).optimal_spread(0.0)
    assert b > a


def test_as_spread_monotonic_in_sigma():
    a = AvellanedaStoikovMM(gamma=0.1, sigma=0.01, k=100.0, T=1.0).optimal_spread(0.0)
    b = AvellanedaStoikovMM(gamma=0.1, sigma=0.10, k=100.0, T=1.0).optimal_spread(0.0)
    assert b > a


def test_as_quote_never_inverts():
    mm = AvellanedaStoikovMM(gamma=0.1, sigma=0.02, k=100.0, T=1.0)
    q = mm.quote(mid_tick=10_000.0, t=0.5, tick_size=0.01)
    assert q.ask_tick > q.bid_tick


def test_as_ttm_clamp_at_terminal():
    mm = AvellanedaStoikovMM(gamma=0.1, sigma=0.02, k=100.0, T=1.0, epsilon=1e-3)
    s = mm.optimal_spread(1.5)
    assert math.isfinite(s) and s > 0


def test_kyle_lambda_formula():
    assert kyle_lambda(2.0, 4.0) == pytest.approx(0.25)


def test_kyle_beta_formula():
    assert kyle_beta(2.0, 4.0) == pytest.approx(2.0)


def test_kyle_validation():
    with pytest.raises(ValueError):
        kyle_lambda(1.0, 0.0)
    with pytest.raises(ValueError):
        kyle_beta(0.0, 1.0)


def test_kyle_informed_trade_direction():
    rng = np.random.default_rng(0)
    t = KyleInformedTrader(sigma_v=1.0, sigma_u=1.0, rng=rng)
    assert t.next_order(101.0, 100.0) > 0
    assert t.next_order(99.0, 100.0) < 0
