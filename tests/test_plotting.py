from __future__ import annotations

import os
from pathlib import Path

from lobsim.backtest import BacktestResult
from lobsim.plotting import render_all


def _fake_result() -> BacktestResult:
    r = BacktestResult()
    r.mid_history = [100.0 + 0.01 * i for i in range(50)]
    r.true_price_history = [100.0 + 0.012 * i for i in range(50)]
    r.pnl_history = [0.1 * i for i in range(50)]
    r.inventory_history = [(-1) ** i for i in range(50)]
    r.quoted_spread_ticks = [2] * 50
    r.adverse_selection = {
        "informed": {10: 0.5, 100: 0.8},
        "uninformed": {10: -0.1, 100: -0.05},
        "all": {10: 0.2, 100: 0.3},
    }
    return r


def test_render_all_creates_files(tmp_path: Path):
    render_all(_fake_result(), tmp_path)
    for name in ("pnl.png", "inventory.png", "prices.png",
                 "spread.png", "adverse_selection.png"):
        f = tmp_path / name
        assert f.exists() and os.path.getsize(f) > 0
