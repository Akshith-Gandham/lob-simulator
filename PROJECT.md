# LOB Simulator — Design Notes

## Architecture

```
cli.py  →  backtest.py  →  engine/  (Cython LOB)
                        →  agents/
                        →  simulator.py
                        →  metrics/
```

The Cython engine is the only compiled layer. Everything else is plain Python.

## Matching engine

`lobsim/engine/`: C declarations in `_structs.pxd`, per-level FIFO ops in `_price_level.pxd`, event records in `_events.pxd`, and the book in `_book.pyx`. All four compile into one extension, `lobsim.engine._book`.

- Prices stored as integer ticks (`$100.02` → `10002` at `tick_size=0.01`). Avoids floating-point equality bugs on price-level keys.
- All book state is C/C++; Python objects exist only at the boundary (`Order` in, `Trade` out).
- Per-price intrusive doubly-linked list of malloc'd nodes + `std::unordered_map` order index → O(1) cancel. Market makers cancel constantly; this has to be fast.
- `std::map<price, PriceLevel*>` (`Ladder`) for price levels: O(log n) insert/remove, ordered iteration. Bids stored at `-price` so `begin()` = best level on both sides.
- Append-only event log as a `std::vector` of plain structs; `events` builds the dicts only when read.
- `lobsim/engine/reference.py` is a pure-Python reference with identical behaviour. `tests/test_engine_differential.py` checks trades, errors, book state and event logs match on random op streams; `benchmarks/bench_engine.py` measures the speedup.
- Both engines copy orders on submit: the caller's `Order` is never mutated.
- STP modes: `none`, `cancel_newest`, `cancel_oldest`, `cancel_both`.
- Order types: limit and market; time in force GTC / IOC / FOK; `post_only` on GTC limits (rejected instead of taking). FOK is all-or-nothing even under STP: the pre-check counts only liquidity the order could actually take.

### Error contract

- **Malformed order or call → exception.** Non-integer fields (`TypeError`; a float would silently lose ticks), out-of-int64 values (`OverflowError`), non-positive quantity or limit price, duplicate live id (`ValueError`, after logging a `reject` event).
- **Market outcome → event, never an exception.** Every outcome is visible in `events`:

| Event | When |
|---|---|
| `submit`, `rest`, `trade`, `cancel`, `modify_reduce` | normal lifecycle |
| `reject` (+`reason`) | order never entered the book: `non_positive_quantity`, `duplicate_order_id`, `non_positive_price`, `post_only_would_take` |
| `expire` (+`quantity`, `reason`) | unfilled quantity dropped: `ioc`, `fok`, `market` (incl. market vs empty book) |
| `cancel_reject` | cancel of an id not on the book |
| `stp_cancel_resting` / `stp_cancel_aggressor` | self-trade prevention removed an order |

Order ids only need to be unique among *live* orders; the backtest uses one counter for every order so ids never repeat.

## Venue frictions

`venue:` in the config (all off by default, so `default.yaml` is a frictionless venue; `configs/realistic.yaml` turns them on):

- `maker_fee_bps` / `taker_fee_bps`: fee per fill in bp of notional, negative = rebate. Charged to cash; reported as `fees_paid`.
- `background_depth` × `background_levels`: other makers' size at each tick either side of mid, posted each step *before* the MM's quotes. At a shared price the MM is queued behind it (real FIFO in the engine), so it only fills once the flow has eaten through that size. This is queue position, conservatively: the MM never advances in the queue, because every resting order is withdrawn at step end.
- `quote_latency_steps`: a quote goes live this many steps after the MM computes it (from the mid and inventory it saw then). Stale quotes get picked off; with depth on, they can also land on the wrong side of the book, where `post_only` (default on) rejects them (`n_quotes_rejected`).

Malformed orders the engine refuses (e.g. a non-positive price on a price path that went negative) are counted in `n_rejected` / `rejection_reasons` and raise a warning rather than being silently dropped.

Effect at 50k steps, 5 seeds, default flow (mean ± sd of final P&L):

| Venue | final P&L | MM fills | fees | post-only rejects | AS cost @10, informed |
|---|---|---|---|---|---|
| frictionless (`default.yaml`) | −122.6 ± 85.1 | 23,883 | 0.0 | 0 | 0.022 |
| fees only | −76.7 ± 84.5 | 23,883 | −45.9 | 0 | 0.022 |
| queue ahead only | −88.5 ± 90.7 | 8,492 | 0.0 | 0 | 0.021 |
| latency only (2 steps) | −1993.8 ± 102.9 | 27,912 | 0.0 | 0 | 0.073 |
| all (`realistic.yaml`) | −605.1 ± 1242.4 | 1,771 | −3.4 | 44,365 | 0.027 |

Latency dominates: per-step volatility (~6 ticks) is large relative to the 2-tick spread, so a 2-step-old quote is routinely stale.

## Order flow

Poisson arrivals at rate `arrival_rate`. Each order:
- Informed (prob `informed_fraction`): side = sign(true − mid), prices from true
- Uninformed: random side, prices from observable mid

The gap between true price and EMA mid is the information advantage that generates adverse-selection cost on the MM's passive fills.

## Avellaneda-Stoikov

Reservation price and optimal spread:

```
r(s, q, t) = s − q·γ·σ²·(T−t)
δ*(t)      = γ·σ²·(T−t) + (2/γ)·ln(1 + γ/k)

bid = r − δ*/2
ask = r + δ*/2
```

Calibration: `k` controls spread magnitude. With fractional vol (`σ=0.02`) and `tick_size=0.01`, the textbook value `k≈1.5` produces a ~100-tick half-spread. Use `k≈100` for a 2-tick target.

`T` defaults to the run horizon (`n_steps × dt`); an explicit `agent.T` shorter than the run is rejected, since past `T` the agent degenerates to a fixed-spread quoter. At `t→T`, clamp `(T−t)` at `epsilon` to prevent the reservation price blowing up. Enforce `min_half_spread_ticks` to prevent crossed quotes.

## Adverse selection

For each passive MM fill, record the mid at fill time and look up mid at `t+h` for each horizon `h`. Cost:

```
cost_h = −sign_MM · (mid_{t+h} − fill_price) · qty
```

Positive = bad for MM. Informed flow should produce positive cost; uninformed near zero.

## P&L accounting

Average-cost basis (not FIFO/LIFO): path-independent realized P&L. Mark-to-market = `cash + inventory × mid`, where cash is net of fees and rebates.

## Running

```bash
make dev          # install + compile Cython
make test         # pytest + hypothesis
make bench        # compiled vs pure-Python engine
make run          # 50k-step default backtest → results/
make notebook     # render analysis.ipynb
```

## File index

```
lobsim/engine/_book.pyx          Cython matching engine (+ _structs/_price_level/_events .pxd)
lobsim/engine/reference.py       pure-Python reference engine
benchmarks/bench_engine.py       engine + backtest speedup
lobsim/price_process.py          GBM / OU / jump-diffusion
lobsim/simulator.py              Poisson order flow
lobsim/backtest.py               Main simulation loop
lobsim/config.py                 Pydantic schema
lobsim/agents/avellaneda_stoikov.py
lobsim/agents/naive_symmetric.py
lobsim/agents/kyle.py
lobsim/metrics/pnl.py
lobsim/metrics/adverse_selection.py
lobsim/metrics/volatility.py
configs/default.yaml             20% informed, GBM, A-S
configs/high_informed.yaml       80% informed, stress test
configs/naive_baseline.yaml      naive MM baseline
configs/realistic.yaml           default + fees, queue ahead, latency
notebooks/analysis.ipynb         A-S vs naive, AS decomposition, Kyle λ
tests/                           unit + property-based + golden fixture
```
