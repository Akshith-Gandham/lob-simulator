from __future__ import annotations

import math

import numpy as np
import pytest

from lobsim.metrics.adverse_selection import AdverseSelectionAnalyzer
from lobsim.metrics.pnl import PnLTracker
from lobsim.metrics.volatility import RollingVolatility


def test_pnl_buy_then_sell_profit():
    p = PnLTracker()
    p.record_fill(side="buy", price=100.0, quantity=10)
    p.record_fill(side="sell", price=101.0, quantity=10)
    assert p.inventory == 0
    assert p.realized == pytest.approx(10.0)
    assert p.mark_to_market(101.0) == pytest.approx(10.0)


def test_pnl_partial_close_proportional():
    p = PnLTracker()
    p.record_fill(side="buy", price=100.0, quantity=10)
    p.record_fill(side="sell", price=102.0, quantity=4)
    assert p.realized == pytest.approx(8.0)
    assert p.inventory == 6


def test_pnl_short_then_cover():
    p = PnLTracker()
    p.record_fill(side="sell", price=100.0, quantity=5)
    p.record_fill(side="buy", price=99.0, quantity=5)
    assert p.realized == pytest.approx(5.0)


def test_pnl_flip_resets_basis():
    p = PnLTracker()
    p.record_fill(side="buy", price=100.0, quantity=5)
    p.record_fill(side="sell", price=110.0, quantity=8)
    assert p.realized == pytest.approx(50.0)
    assert p.inventory == -3
    assert p.mark_to_market(110.0) == pytest.approx(50.0)


def test_informed_flow_has_positive_cost():
    a = AdverseSelectionAnalyzer(horizons=(2,))
    for px in [100.0, 100.0, 101.0, 101.0, 102.0, 102.0]:
        idx = a.record_mid(px)
        if px == 100.0 and len(a.fills) < 2:
            a.record_fill(idx_in_series=idx, t=0.0, mm_side="sell",
                          fill_price=100.0, quantity=1,
                          counterparty_informed=True)
    agg = a.aggregate()
    assert agg["informed"][2] > 0


def test_zero_drift_no_cost():
    a = AdverseSelectionAnalyzer(horizons=(1,))
    for px in [100.0] * 5:
        idx = a.record_mid(px)
        if len(a.fills) == 0:
            a.record_fill(idx_in_series=idx, t=0.0, mm_side="sell",
                          fill_price=100.0, quantity=1,
                          counterparty_informed=False)
    agg = a.aggregate()
    assert agg["uninformed"][1] == 0


def test_volatility_converges():
    rng = np.random.default_rng(0)
    sigma = 0.05
    v = RollingVolatility(window=2000)
    price = 100.0
    v.update(price)
    last = None
    for _ in range(5_000):
        price *= math.exp(sigma * rng.standard_normal() - 0.5 * sigma ** 2)
        last = v.update(price)
    assert last is not None
    assert abs(last - sigma) < 0.005
