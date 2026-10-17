from __future__ import annotations

import itertools
import math
import warnings
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from lobsim.agents.avellaneda_stoikov import AvellanedaStoikovMM
from lobsim.agents.base import MarketMakerBase, Quote
from lobsim.agents.naive_symmetric import NaiveSymmetricMM
from lobsim.config import BacktestConfig
from lobsim.engine import LimitOrderBook, Order, Trade
from lobsim.metrics.adverse_selection import AdverseSelectionAnalyzer
from lobsim.metrics.pnl import PnLTracker
from lobsim.price_process import (
    GeometricBrownianMotion,
    JumpDiffusion,
    OrnsteinUhlenbeck,
    PriceProcess,
)
from lobsim.simulator import IncomingOrder, OrderFlowSimulator

MM_TRADER_ID = 1
TRADER_ID_INFORMED = 2
TRADER_ID_UNINFORMED = 3
TRADER_ID_BACKGROUND = 4


# ------------------------------------------------------------------ factories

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
            gamma=a.gamma, sigma=a.sigma, k=a.k, T=cfg.agent_T,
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


def make_order_flow(cfg: BacktestConfig, rng: np.random.Generator) -> OrderFlowSimulator:
    return OrderFlowSimulator(
        rng=rng,
        tick_size=cfg.tick_size,
        arrival_rate=cfg.flow.arrival_rate,
        informed_fraction=cfg.flow.informed_fraction,
        mean_size=cfg.flow.mean_size,
        aggressive_fraction=cfg.flow.aggressive_fraction,
    )


def spawn_rngs(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Independent (price, flow) generators derived from one seed."""
    master = np.random.default_rng(seed)
    price_seed, flow_seed = master.integers(0, 2 ** 31 - 1, size=2)
    return np.random.default_rng(int(price_seed)), np.random.default_rng(int(flow_seed))


# --------------------------------------------------------------------- result

@dataclass
class BacktestResult:
    mid_history: list[float] = field(default_factory=list)
    true_price_history: list[float] = field(default_factory=list)
    pnl_history: list[float] = field(default_factory=list)
    inventory_history: list[int] = field(default_factory=list)
    # NaN while no MM quote is live (the first quote_latency_steps steps).
    quoted_spread_ticks: list[float] = field(default_factory=list)
    flow_side_history: list[int] = field(default_factory=list)
    n_trades: int = 0
    n_mm_fills: int = 0
    # Orders the engine refused as malformed; anything here is a bug or an
    # unrealistic price path (e.g. a non-positive price), so it is surfaced.
    n_rejected: int = 0
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    # Post-only MM quotes that would have crossed the book.
    n_quotes_rejected: int = 0
    fees_paid: float = 0.0
    adverse_selection: dict[str, dict[int, float]] = field(default_factory=dict)
    final_pnl: float = 0.0


# ----------------------------------------------------------------------- loop

def run_backtest(cfg: BacktestConfig) -> BacktestResult:
    """Each step: move the true price, update the observed mid, refresh other
    makers' depth, let the MM quote, route one incoming order, withdraw every
    resting order, record the step."""
    price_rng, flow_rng = spawn_rngs(cfg.seed)
    price_process = make_price_process(cfg, price_rng)
    flow = make_order_flow(cfg, flow_rng)
    run = _Run(cfg, make_agent(cfg))

    mid = cfg.price_process.initial_price
    t = 0.0
    for step in range(cfg.n_steps):
        t += cfg.dt
        true_price = price_process.step(cfg.dt)
        mid = cfg.mid_ema_alpha * true_price + (1.0 - cfg.mid_ema_alpha) * mid

        run.begin_step(step, t, mid)
        run.post_background_depth()
        quote = run.post_quotes()
        run.route_incoming(flow.next_order(true_price, mid))
        run.withdraw_orders()
        run.end_step(true_price, quote)
    return run.finish()


class _Run:
    """Mutable state of one backtest, advanced one step at a time."""

    def __init__(self, cfg: BacktestConfig, agent: MarketMakerBase) -> None:
        self.cfg = cfg
        self.venue = cfg.venue
        self.agent = agent
        self.book = LimitOrderBook(cfg.stp_mode)
        self.pnl = PnLTracker()
        self.adverse_selection = AdverseSelectionAnalyzer()
        self.result = BacktestResult()
        self._order_ids = itertools.count()     # one id space for every order
        self._pending_quotes: deque[Quote] = deque()
        self._rejections: Counter[str] = Counter()
        # current step
        self._step = 0
        self._t = 0.0
        self._mid = 0.0
        self._mid_idx = 0
        self._resting: list[int] = []

    def begin_step(self, step: int, t: float, mid: float) -> None:
        self._step, self._t, self._mid = step, t, mid
        self._mid_idx = self.adverse_selection.record_mid(mid)
        self._resting = []

    def post_background_depth(self) -> None:
        """Other makers' depth around mid. Posted before the MM's quotes, so at
        a shared price the MM is queued behind it and fills only after it."""
        depth = self.venue.background_depth
        if depth == 0:
            return
        mid_tick = self._mid_tick()
        for k in range(self.venue.background_levels):
            self._rest("buy", mid_tick - 1 - k, depth, TRADER_ID_BACKGROUND)
            self._rest("sell", mid_tick + 1 + k, depth, TRADER_ID_BACKGROUND)

    def post_quotes(self) -> Quote | None:
        """Compute a quote from what the MM sees now, and post the one computed
        ``quote_latency_steps`` steps ago. A fill here means the MM took
        liquidity (only possible with ``post_only`` off)."""
        self._pending_quotes.append(self.agent.quote(
            mid_tick=self._mid_tick(), t=self._t, tick_size=self.cfg.tick_size))
        if len(self._pending_quotes) <= self.venue.quote_latency_steps:
            return None
        quote = self._pending_quotes.popleft()
        post_only = self.cfg.agent.post_only
        bid_trades = self._rest("buy", quote.bid_tick, quote.bid_qty, MM_TRADER_ID,
                                post_only=post_only)
        ask_trades = self._rest("sell", quote.ask_tick, quote.ask_qty, MM_TRADER_ID,
                                post_only=post_only)
        for trade in bid_trades:
            self._record_mm_fill(trade, "buy", passive=False, counterparty_informed=False)
        for trade in ask_trades:
            self._record_mm_fill(trade, "sell", passive=False, counterparty_informed=False)
        return quote

    def route_incoming(self, incoming: IncomingOrder) -> None:
        """Send one IOC order from the flow; credit any MM quote it hits."""
        trader = TRADER_ID_INFORMED if incoming.is_informed else TRADER_ID_UNINFORMED
        _, trades = self._submit(incoming.side, incoming.price_tick, incoming.quantity,
                                 trader, "ioc")
        self.result.n_trades += len(trades)
        for trade in trades:
            if trade.passive_trader_id == MM_TRADER_ID:
                mm_side = "sell" if trade.aggressor_side == "buy" else "buy"
                self._record_mm_fill(trade, mm_side, passive=True,
                                     counterparty_informed=incoming.is_informed)
        self.result.flow_side_history.append(+1 if incoming.side == "buy" else -1)

    def withdraw_orders(self) -> None:
        """Pull everything still resting; each step starts from an empty book."""
        for oid in self._resting:
            if self.book.contains(oid):
                self.book.cancel(oid)

    def end_step(self, true_price: float, quote: Quote | None) -> None:
        r = self.result
        r.mid_history.append(self._mid)
        r.true_price_history.append(true_price)
        r.pnl_history.append(self.pnl.mark_to_market(self._mid))
        r.inventory_history.append(self.pnl.inventory)
        r.quoted_spread_ticks.append(
            quote.ask_tick - quote.bid_tick if quote is not None else math.nan)
        self.pnl.snapshot(self._t, self._mid)

    def finish(self) -> BacktestResult:
        r = self.result
        r.adverse_selection = self.adverse_selection.aggregate()
        r.final_pnl = r.pnl_history[-1] if r.pnl_history else 0.0
        r.fees_paid = self.pnl.fees_paid
        r.rejection_reasons = dict(self._rejections)
        if r.n_rejected:
            warnings.warn(f"{r.n_rejected} orders rejected: {r.rejection_reasons}",
                          stacklevel=2)
        return r

    # ------------------------------------------------------------- helpers

    def _mid_tick(self) -> int:
        return int(round(self._mid / self.cfg.tick_size))

    def _submit(self, side: str, price_tick: int, qty: int, trader_id: int, tif: str,
                *, post_only: bool = False) -> tuple[int, list[Trade]]:
        """Submit under a fresh id. A malformed order is counted, not raised."""
        oid = next(self._order_ids)
        order = Order(order_id=oid, side=side, price=price_tick, quantity=qty,
                      trader_id=trader_id, tif=tif, post_only=post_only,
                      timestamp=self._step)
        try:
            return oid, self.book.submit(order)
        except ValueError as exc:
            self.result.n_rejected += 1
            self._rejections[str(exc)] += 1
            return oid, []

    def _rest(self, side: str, price_tick: int, qty: int, trader_id: int, *,
              post_only: bool = False) -> list[Trade]:
        """Submit a GTC order to rest for this step; returns any immediate fills."""
        oid, trades = self._submit(side, price_tick, qty, trader_id, "gtc",
                                   post_only=post_only)
        if self.book.contains(oid):
            self._resting.append(oid)
        elif post_only and not trades and trader_id == MM_TRADER_ID:
            self.result.n_quotes_rejected += 1
        return trades

    def _record_mm_fill(self, trade: Trade, mm_side: str, *, passive: bool,
                        counterparty_informed: bool) -> None:
        """Book an MM fill into agent, P&L (with maker/taker fee) and fill count.
        Only passive fills feed adverse selection: that metric is about being
        picked off."""
        tick = self.cfg.tick_size
        qty = int(trade.quantity)
        price = trade.price * tick
        fee_bps = self.venue.maker_fee_bps if passive else self.venue.taker_fee_bps
        self.agent.on_fill(side=mm_side, price_tick=int(trade.price), quantity=qty,
                           tick_size=tick)
        self.pnl.record_fill(side=mm_side, price=price, quantity=qty,
                             fee=price * qty * fee_bps / 1e4)
        self.result.n_mm_fills += 1
        if passive:
            self.adverse_selection.record_fill(
                idx_in_series=self._mid_idx, t=self._t, mm_side=mm_side,
                fill_price=price, quantity=qty,
                counterparty_informed=counterparty_informed,
            )


__all__ = [
    "BacktestResult",
    "make_agent",
    "make_order_flow",
    "make_price_process",
    "run_backtest",
    "spawn_rngs",
]
