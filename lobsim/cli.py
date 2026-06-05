from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from lobsim.backtest import run_backtest
from lobsim.calibrate import calibrate_from_ticker
from lobsim.config import BacktestConfig
from lobsim.plotting import render_all


def _load_config(path: Path | None, overrides: dict) -> BacktestConfig:
    base: dict = {}
    if path is not None:
        with open(path) as f:
            base = yaml.safe_load(f) or {}
    base.update({k: v for k, v in overrides.items() if v is not None})
    return BacktestConfig(**base)


def _run(args: argparse.Namespace) -> int:
    cfg = _load_config(
        Path(args.config) if args.config else None,
        {"n_steps": args.steps, "seed": args.seed},
    )
    result = run_backtest(cfg)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "mid": result.mid_history,
        "true_price": result.true_price_history,
        "pnl": result.pnl_history,
        "inventory": result.inventory_history,
        "spread_ticks": result.quoted_spread_ticks,
    })
    df.to_csv(out / "history.csv", index_label="step")
    try:
        df.to_parquet(out / "history.parquet")
    except ImportError:
        pass

    summary = {
        "final_pnl": result.final_pnl,
        "n_trades": result.n_trades,
        "n_mm_fills": result.n_mm_fills,
        "adverse_selection": {
            k: {str(h): v for h, v in d.items()}
            for k, d in result.adverse_selection.items()
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    if not args.no_plots:
        render_all(result, out)

    print(f"final_pnl={result.final_pnl:+.4f}  "
          f"trades={result.n_trades}  mm_fills={result.n_mm_fills}")
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    params = calibrate_from_ticker(
        ticker=args.ticker,
        period=args.period,
        interval=args.interval,
        process=args.process,
    )
    meta_keys = ("_kurtosis", "_n_bars", "_ticker", "note")
    display = {k: v for k, v in params.items() if not k.startswith("_")}
    meta = {k: params[k] for k in meta_keys if k in params}
    print(f"Calibrated from {args.ticker!r} ({params.get('_n_bars')} bars, "
          f"kurtosis={params.get('_kurtosis'):.3f})")
    print(f"Process: {display}")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict = {}
        if out_path.exists():
            with open(out_path) as f:
                existing = yaml.safe_load(f) or {}
        existing.setdefault("price_process", {}).update(display)
        with open(out_path, "w") as f:
            yaml.safe_dump(existing, f, default_flow_style=False, sort_keys=False)
        print(f"Written to {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lobsim")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run a backtest")
    run.add_argument("--config", help="YAML config path")
    run.add_argument("--steps", type=int, help="override n_steps")
    run.add_argument("--seed", type=int, help="override RNG seed")
    run.add_argument("--out", default="results", help="output directory")
    run.add_argument("--no-plots", action="store_true", help="skip rendering plots")
    run.set_defaults(func=_run)

    cal = sub.add_parser("calibrate", help="calibrate price-process params from real data")
    cal.add_argument("--ticker", required=True, help="Yahoo Finance ticker (e.g. SPY, BTC-USD)")
    cal.add_argument("--period", default="2y", help="lookback period (default: 2y)")
    cal.add_argument("--interval", default="1d", help="bar frequency (default: 1d)")
    cal.add_argument("--process", choices=["gbm", "jump", "auto"], default="auto")
    cal.add_argument("--out", help="YAML file to write/update with calibrated params")
    cal.set_defaults(func=_calibrate)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
