# LOB Simulator

A limit order book simulator with a Cython matching engine, Poisson order flow (informed + uninformed traders), and pluggable market-making agents. Built to study market microstructure and optimal market-making in a controlled setting.

## What's in here

**Matching engine** (`lobsim/_engine.pyx`): price-time priority, O(1) cancel via doubly-linked list per price level, SortedDict for O(log n) level management, self-trade prevention. Prices stored as integer ticks to avoid floating-point equality bugs.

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

## Test

```bash
make test
```

Covers: matching engine unit tests, property-based invariant tests (hypothesis), golden fixture replay, agent formula checks, metrics, full backtest runs.

## Output format

`summary.json`:

```json
{
  "final_pnl": 99.42,
  "n_trades": 847,
  "n_mm_fills": 847,
  "adverse_selection": {
    "informed":   {"10": 0.031, "100": 0.089, "1000": 0.142},
    "uninformed": {"10": 0.001, "100": 0.003, "1000": 0.002},
    "all":        {"10": 0.008, "100": 0.022, "1000": 0.034}
  }
}
```

## Project layout

```
lobsim/
├── _engine.pyx          # Cython LOB — matching, cancel, STP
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
configs/
notebooks/
tests/
```

## License

MIT
