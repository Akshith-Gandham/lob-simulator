# LOB Simulator

A limit order book simulator with a Cython matching engine, Poisson order flow (informed + uninformed traders), and pluggable market-making agents. Built to study market microstructure and optimal market-making in a controlled setting.

## What's in here

**Matching engine** (`lobsim/engine/`): price-time priority, GTC / IOC / FOK / post-only, self-trade prevention, prices stored as integer ticks (non-integer input is rejected). Every outcome, including rejections and expired IOC / FOK / market quantity, is in the event log. All book state is in C/C++: `std::map` of price levels (O(log n)), an intrusive doubly-linked FIFO per level, and an `std::unordered_map` order index for O(1) cancel. About 5x faster than the original pure-Python engine and 7x faster than the pure-Python reference (`lobsim/engine/reference.py`), which a differential property test checks it against (`make bench`).

**Agents:**
- `AvellanedaStoikovMM` — inventory-aware reservation price + optimal spread (A-S 2008)
- `NaiveSymmetricMM` — fixed spread baseline
- `KyleInformedTrader` — Kyle (1985) lambda and beta utilities

**Metrics:**
- `PnLTracker` — realized + mark-to-market with average-cost accounting
- `AdverseSelectionAnalyzer` — post-fill mid drift decomposed by counterparty type (informed vs uninformed) across multiple horizons
- `RollingVolatility` — windowed log-return estimator

**Price processes:** GBM, Ornstein-Uhlenbeck, jump-diffusion (Merton).

## Install

Requires Python 3.10+ and a C compiler.

```bash
pip install -e ".[dev]"
python setup.py build_ext --inplace
```

Or:

```bash
make dev
```

## Run

```bash
python -m lobsim run --config configs/default.yaml --steps 50000 --seed 42 --out results/
```

Output: `results/history.csv`, `results/summary.json`, and five PNG plots.

Three configs are provided:

| Config | Description |
|--------|-------------|
| `configs/default.yaml` | GBM, 20% informed, A-S MM |
| `configs/high_informed.yaml` | 80% informed, higher vol, stress test |
| `configs/naive_baseline.yaml` | Same flow as default, naive MM |
| `configs/realistic.yaml` | Default plus venue frictions: maker/taker fees, depth queued ahead of the MM, quote latency |

## Test

```bash
make test
```

Covers: matching engine unit tests, property-based invariant tests (hypothesis), golden fixture replay, agent formula checks, metrics, full backtest runs.

## Output format

`summary.json` (example: `default.yaml`, 50,000 steps, seed 42, at commit fe94d2e):

```json
{
  "final_pnl": 85.23,
  "n_trades": 24122,
  "n_mm_fills": 24122,
  "fees_paid": 0.0,
  "n_quotes_rejected": 0,
  "n_rejected": 0,
  "rejection_reasons": {},
  "adverse_selection": {
    "informed":   {"10": 0.018, "100": 0.017, "1000": 0.060},
    "uninformed": {"10": -0.008, "100": -0.007, "1000": -0.025},
    "all":        {"10": 0.001, "100": 0.002, "1000": 0.004}
  }
}
```

Final P&L varies a lot across seeds (sd about 85 at 50,000 steps), so treat a single value as a format example. The committed `results/summary.json` (P&L 508.1, 24,641 fills) was produced by an earlier build and does not reproduce at this commit; its adverse-selection drifts do.

## Project layout

```
lobsim/
├── engine/
│   ├── _structs.pxd     # enums, RestingOrder / PriceLevel structs, Ladder
│   ├── _price_level.pxd # FIFO queue ops on one price level
│   ├── _events.pxd      # event-log record and its dict form
│   ├── _book.pyx        # Order, Trade, LimitOrderBook (matching, cancel, STP)
│   └── reference.py     # pure-Python reference (test oracle, benchmark baseline)
├── price_process.py
├── simulator.py
├── backtest.py
├── config.py
├── cli.py
├── plotting.py
├── agents/
│   ├── base.py
│   ├── avellaneda_stoikov.py
│   ├── naive_symmetric.py
│   └── kyle.py
└── metrics/
    ├── pnl.py
    ├── adverse_selection.py
    └── volatility.py
benchmarks/
configs/
notebooks/
tests/
```

## License

MIT
