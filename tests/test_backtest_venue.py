"""Venue frictions: unique ids, surfaced rejections, fees, queue ahead, latency."""
from __future__ import annotations

import math

import pytest

import lobsim.backtest as backtest
from lobsim.backtest import run_backtest
from lobsim.config import BacktestConfig

STEPS = 3000


def cfg(**venue) -> BacktestConfig:
    return BacktestConfig(n_steps=STEPS, seed=3, venue=venue)


def test_every_order_gets_a_unique_id(monkeypatch):
    seen: list[int] = []

    class Recording(backtest.LimitOrderBook):
        def submit(self, order):
            seen.append(order.order_id)
            return super().submit(order)

    monkeypatch.setattr(backtest, "LimitOrderBook", Recording)
    r = run_backtest(cfg(background_depth=5))
    assert len(seen) == len(set(seen))
    assert r.n_rejected == 0


def test_malformed_orders_are_counted_and_warned(monkeypatch):
    real_quote = backtest.AvellanedaStoikovMM.quote

    def zero_size_quote(self, **kw):
        q = real_quote(self, **kw)
        return backtest.Quote(q.bid_tick, q.ask_tick, 0, q.ask_qty)

    monkeypatch.setattr(backtest.AvellanedaStoikovMM, "quote", zero_size_quote)
    with pytest.warns(UserWarning, match="orders rejected"):
        r = run_backtest(BacktestConfig(n_steps=50, seed=1))
    assert r.n_rejected == 50
    assert r.rejection_reasons == {"quantity must be positive": 50}


def test_fees_change_cash_not_fills():
    base = run_backtest(cfg())
    rebate = run_backtest(cfg(maker_fee_bps=-1.0, taker_fee_bps=5.0))
    assert rebate.n_mm_fills == base.n_mm_fills
    assert rebate.fees_paid < 0                      # all MM fills here are maker
    assert rebate.final_pnl == pytest.approx(base.final_pnl - rebate.fees_paid)


def test_queue_ahead_reduces_mm_fills():
    alone = run_backtest(cfg())
    queued = run_backtest(cfg(background_depth=20))
    assert queued.n_mm_fills < alone.n_mm_fills
    assert queued.n_trades > alone.n_trades          # flow now also hits other makers


def test_latency_delays_first_quote_and_changes_fills():
    fresh = run_backtest(cfg())
    stale = run_backtest(cfg(quote_latency_steps=5))
    assert all(math.isnan(s) for s in stale.quoted_spread_ticks[:5])
    assert not math.isnan(stale.quoted_spread_ticks[5])
    assert stale.pnl_history != fresh.pnl_history


def test_post_only_quotes_never_take():
    # Deep book + stale quotes: the MM's quote sometimes lands on the other side.
    r = run_backtest(BacktestConfig(n_steps=STEPS, seed=3,
                                    venue={"background_depth": 5,
                                           "quote_latency_steps": 20}))
    assert r.n_quotes_rejected > 0 and r.n_rejected == 0

    taking = run_backtest(BacktestConfig(n_steps=STEPS, seed=3,
                                         agent={"post_only": False},
                                         venue={"background_depth": 5,
                                                "quote_latency_steps": 20}))
    assert taking.n_quotes_rejected == 0
    assert taking.n_mm_fills > r.n_mm_fills          # the crossing quotes now take
