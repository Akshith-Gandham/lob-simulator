"""Compiled engine vs pure-Python reference.

    python benchmarks/bench_engine.py [--ops 200000] [--steps 10000]

1. Engine micro-benchmark: a deep book under a mixed stream of passive limits,
   cancels, marketable limits and market orders (Order construction included).
2. End-to-end backtest with each engine (results are checked to be identical).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import lobsim.backtest as backtest
from lobsim.engine import _book as cy
from lobsim.engine import reference as py
from lobsim.config import BacktestConfig


def make_ops(n: int, seed: int = 0) -> list[tuple]:
    rng = np.random.default_rng(seed)
    kinds = rng.choice(4, size=n, p=[0.55, 0.30, 0.10, 0.05])
    sides = rng.integers(0, 2, size=n)
    offsets = np.abs(rng.normal(0, 15, size=n)).astype(int)
    qtys = rng.integers(1, 20, size=n)
    back = rng.integers(1, 2000, size=n)
    ops: list[tuple] = []
    mid = 10_000
    next_id = 1
    for i in range(n):
        side = "buy" if sides[i] == 0 else "sell"
        k = kinds[i]
        if k == 0:    # passive limit
            px = mid - 1 - offsets[i] if side == "buy" else mid + 1 + offsets[i]
            ops.append(("limit", next_id, side, int(px), int(qtys[i]), "gtc"))
            next_id += 1
        elif k == 1:  # cancel a recent order (may already be gone)
            ops.append(("cancel", max(1, next_id - int(back[i]))))
        elif k == 2:  # marketable limit, IOC
            px = mid + 3 if side == "buy" else mid - 3
            ops.append(("limit", next_id, side, px, int(qtys[i]) * 3, "ioc"))
            next_id += 1
        else:
            ops.append(("market", next_id, side, int(qtys[i]) * 5))
            next_id += 1
    return ops


def run_ops(mod, ops: list[tuple]) -> tuple[float, int]:
    book = mod.LimitOrderBook()
    Order = mod.Order
    n_trades = 0
    t0 = time.perf_counter()
    for op in ops:
        if op[0] == "limit":
            n_trades += len(book.submit(Order(op[1], op[2], op[3], op[4], tif=op[5])))
        elif op[0] == "cancel":
            book.cancel(op[1])
        else:
            n_trades += len(book.submit(Order(op[1], op[2], 0, op[3],
                                              order_type="market")))
    return time.perf_counter() - t0, n_trades


def run_backtest_with(mod, cfg: BacktestConfig):
    saved = backtest.LimitOrderBook, backtest.Order
    backtest.LimitOrderBook, backtest.Order = mod.LimitOrderBook, mod.Order
    try:
        t0 = time.perf_counter()
        result = backtest.run_backtest(cfg)
        return time.perf_counter() - t0, result
    finally:
        backtest.LimitOrderBook, backtest.Order = saved


def best_of(fn, repeats: int):
    runs = [fn() for _ in range(repeats)]
    return min(runs, key=lambda r: r[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", type=int, default=200_000)
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    ops = make_ops(args.ops)
    t_py, tr_py = best_of(lambda: run_ops(py, ops), args.repeats)
    t_cy, tr_cy = best_of(lambda: run_ops(cy, ops), args.repeats)
    assert tr_py == tr_cy, (tr_py, tr_cy)
    print(f"engine   {args.ops:,} ops, {tr_cy:,} trades")
    print(f"  python  {t_py:7.3f}s  {args.ops / t_py / 1e3:8.0f}k ops/s")
    print(f"  cython  {t_cy:7.3f}s  {args.ops / t_cy / 1e3:8.0f}k ops/s"
          f"  ({t_py / t_cy:.1f}x)")

    cfg = BacktestConfig(n_steps=args.steps)
    t_py, r_py = best_of(lambda: run_backtest_with(py, cfg), args.repeats)
    t_cy, r_cy = best_of(lambda: run_backtest_with(cy, cfg), args.repeats)
    assert r_py.pnl_history == r_cy.pnl_history
    assert r_py.adverse_selection == r_cy.adverse_selection
    print(f"backtest {args.steps:,} steps (identical results)")
    print(f"  python  {t_py:7.3f}s")
    print(f"  cython  {t_cy:7.3f}s  ({t_py / t_cy:.1f}x)")


if __name__ == "__main__":
    main()
