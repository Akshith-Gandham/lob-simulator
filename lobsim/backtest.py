from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lobsim._engine import LimitOrderBook, Order
from lobsim.agents.avellaneda_stoikov import AvellanedaStoikovMM
from lobsim.agents.base import MarketMakerBase
from lobsim.agents.naive_symmetric import NaiveSymmetricMM
from lobsim.config import BacktestConfig
from lobsim.metrics.adverse_selection import AdverseSelectionAnalyzer
from lobsim.metrics.pnl import PnLTracker
from lobsim.metrics.volatility import RollingVolatility
from lobsim.price_process import (
    GeometricBrownianMotion,
    JumpDiffusion,
    OrnsteinUhlenbeck,
    PriceProcess,
)
from lobsim.simulator import OrderFlowSimulator

MM_TRADER_ID = 1
TRADER_ID_INFORMED = 2
TRADER_ID_UNINFORMED = 3


def make_price_process(cfg: BacktestConfig, rng: np.random.Generator) -> PriceProcess:
    p = cfg.price_process
    if p.kind == "gbm":
        return GeometricBrownianMotion(p.mu, p.sigma, p.initial_price, rng)
    if p.kind == "ou":
        return OrnsteinUhlenbeck(p.theta, p.mean, p.sigma, p.initial_price, rng)
    if p.kind == "jump":
        return JumpDiffusion(
            p.mu, p.sigma, p.jump_intensity, p.jump_mean, p.jump_std,
            p.initial_price, rng,
        )
    raise ValueError(f"unknown price-process kind {p.kind!r}")


def make_agent(cfg: BacktestConfig) -> MarketMakerBase:
    a = cfg.agent
    if a.kind == "avellaneda_stoikov":
        return AvellanedaStoikovMM(
            gamma=a.gamma, sigma=a.sigma, k=a.k, T=a.T,
            quote_size=a.quote_size, min_half_spread_ticks=a.min_half_spread_ticks,
            trader_id=MM_TRADER_ID,
        )
    if a.kind == "naive_symmetric":
        return NaiveSymmetricMM(
            half_spread_ticks=a.half_spread_ticks,
            quote_size=a.quote_size,
            trader_id=MM_TRADER_ID,
        )
    raise ValueError(f"unknown agent kind {a.kind!r}")


@dataclass
class BacktestResult:
    mid_history: list[float] = field(default_factory=list)
    true_price_history: list[float] = field(default_factory=list)
    pnl_history: list[float] = field(default_factory=list)
    inventory_history: list[int] = field(default_factory=list)
    quoted_spread_ticks: list[int] = field(default_factory=list)
    flow_side_history: list[int] = field(default_factory=list)
    n_trades: int = 0
    n_mm_fills: int = 0
    adverse_selection: dict[str, dict[int, float]] = field(default_factory=dict)
    final_pnl: float = 0.0


def run_backtest(cfg: BacktestConfig) -> BacktestResult:
    master = np.random.default_rng(cfg.seed)
    price_seed, flow_seed = master.integers(0, 2 ** 31 - 1, size=2)
    price_rng = np.random.default_rng(int(price_seed))
    flow_rng = np.random.default_rng(int(flow_seed))

    price_process = make_price_process(cfg, price_rng)
    agent = make_agent(cfg)
    flow = OrderFlowSimulator(
        rng=flow_rng,
        tick_size=cfg.tick_size,
        arrival_rate=cfg.flow.arrival_rate,
        informed_fraction=cfg.flow.informed_fraction,
        mean_size=cfg.flow.mean_size,
        aggressive_fraction=cfg.flow.aggressive_fraction,
    )

    book = LimitOrderBook(cfg.stp_mode)
    pnl = PnLTracker()
    asel = AdverseSelectionAnalyzer()
    rolling_vol = RollingVolatility(window=500)
    result = BacktestResult()

    ema_mid = cfg.price_process.initial_price
    ema_alpha = cfg.mid_ema_alpha

    t = 0.0
    next_oid = 0
    for step in range(cfg.n_steps):
        t += cfg.dt
        true_p = price_process.step(cfg.dt)
        rolling_vol.update(true_p)

        ema_mid = ema_alpha * true_p + (1.0 - ema_alpha) * ema_mid
        mid_tick = int(round(ema_mid / cfg.tick_size))
        mid_price = mid_tick * cfg.tick_size

        step_mid_idx = asel.record_mid(ema_mid)

        q = agent.quote(
            mid_tick=mid_tick,
            t=min(t, cfg.agent.T - 1e-6),
            tick_size=cfg.tick_size,
        )
        bid_oid = next_oid; next_oid += 1
        ask_oid = next_oid; next_oid += 1

        bid_trades = _safe_submit(book, Order(
            order_id=bid_oid, side="buy", price=q.bid_tick, quantity=q.bid_qty,
            trader_id=MM_TRADER_ID, tif="gtc", timestamp=step,
        ))
        ask_trades = _safe_submit(book, Order(
            order_id=ask_oid, side="sell", price=q.ask_tick, quantity=q.ask_qty,
            trader_id=MM_TRADER_ID, tif="gtc", timestamp=step,
        ))

        for tr in bid_trades:
            _record_mm_fill(agent, pnl, asel, tr, "buy", t, step_mid_idx,
                            cfg.tick_size, counterparty_informed=False,
                            result=result, aggressive=True)
        for tr in ask_trades:
            _record_mm_fill(agent, pnl, asel, tr, "sell", t, step_mid_idx,
                            cfg.tick_size, counterparty_informed=False,
                            result=result, aggressive=True)

        incoming = flow.next_order(true_p, ema_mid)
        trader = TRADER_ID_INFORMED if incoming.is_informed else TRADER_ID_UNINFORMED
        flow_trades = _safe_submit(book, Order(
            order_id=incoming.order_id, side=incoming.side,
            price=incoming.price_tick, quantity=incoming.quantity,
            trader_id=trader, tif="ioc", timestamp=step,
        ))
        result.n_trades += len(flow_trades)
        for tr in flow_trades:
            if tr.passive_trader_id != MM_TRADER_ID:
                continue
            mm_side = "sell" if tr.aggressor_side == "buy" else "buy"
            _record_mm_fill(agent, pnl, asel, tr, mm_side, t, step_mid_idx,
                            cfg.tick_size,
                            counterparty_informed=incoming.is_informed,
                            result=result, aggressive=False)

        result.flow_side_history.append(+1 if incoming.side == "buy" else -1)

        book.cancel(bid_oid)
        book.cancel(ask_oid)

        result.mid_history.append(ema_mid)
        result.true_price_history.append(true_p)
        result.pnl_history.append(pnl.mark_to_market(ema_mid))
        result.inventory_history.append(pnl.inventory)
        result.quoted_spread_ticks.append(q.ask_tick - q.bid_tick)
        pnl.snapshot(t, ema_mid)

    result.adverse_selection = asel.aggregate()
    result.final_pnl = result.pnl_history[-1] if result.pnl_history else 0.0
    return result


def _safe_submit(book: LimitOrderBook, order: Order) -> list:
    try:
        return book.submit(order)
    except (ValueError, KeyError):
        return []


def _record_mm_fill(agent, pnl, asel, trade, mm_side, t, step_mid_idx,
                    tick_size, *, counterparty_informed, result, aggressive):
    qty = int(trade.quantity)
    px = trade.price * tick_size
    agent.on_fill(side=mm_side, price_tick=int(trade.price), quantity=qty,
                  tick_size=tick_size)
    pnl.record_fill(side=mm_side, price=px, quantity=qty)
    result.n_mm_fills += 1
    if not aggressive:
        asel.record_fill(idx_in_series=step_mid_idx, t=t, mm_side=mm_side,
                         fill_price=px, quantity=qty,
                         counterparty_informed=counterparty_informed)


__all__ = ["BacktestResult", "make_agent", "make_price_process", "run_backtest"]
