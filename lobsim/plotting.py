from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

if TYPE_CHECKING:
    from lobsim.backtest import BacktestResult


def plot_pnl(result: "BacktestResult", out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(result.pnl_history, lw=0.8)
    ax.set_title("Mark-to-market P&L")
    ax.set_xlabel("step"); ax.set_ylabel("P&L")
    ax.axhline(0, color="black", lw=0.5)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_inventory(result: "BacktestResult", out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(result.inventory_history, lw=0.8, color="darkorange")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title("Inventory path")
    ax.set_xlabel("step"); ax.set_ylabel("inventory")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_prices(result: "BacktestResult", out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(result.mid_history, lw=0.6, label="mid")
    ax.plot(result.true_price_history, lw=0.6, alpha=0.7, label="true")
    ax.set_title("Mid vs true price")
    ax.set_xlabel("step"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_spread(result: "BacktestResult", out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(result.quoted_spread_ticks, lw=0.6, color="green")
    ax.set_title("Best bid-ask spread (ticks)")
    ax.set_xlabel("step"); ax.set_ylabel("ticks")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_adverse_selection(result: "BacktestResult", out_path: str | Path) -> None:
    data = result.adverse_selection
    if not data:
        fig, ax = plt.subplots(); ax.text(0.5, 0.5, "no AS data", ha="center")
        fig.savefig(out_path, dpi=120); plt.close(fig)
        return
    horizons = sorted(next(iter(data.values())).keys())
    x = np.arange(len(horizons))
    width = 0.28
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, key in enumerate(("informed", "uninformed", "all")):
        ys = [data[key][h] for h in horizons]
        ax.bar(x + (i - 1) * width, ys, width, label=key)
    ax.set_xticks(x); ax.set_xticklabels([str(h) for h in horizons])
    ax.set_xlabel("horizon (steps)"); ax.set_ylabel("AS cost per fill")
    ax.set_title("Adverse-selection cost by counterparty type")
    ax.axhline(0, color="black", lw=0.5)
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def render_all(result: "BacktestResult", out_dir: str | Path) -> None:
    p = Path(out_dir); p.mkdir(parents=True, exist_ok=True)
    plot_pnl(result, p / "pnl.png")
    plot_inventory(result, p / "inventory.png")
    plot_prices(result, p / "prices.png")
    plot_spread(result, p / "spread.png")
    plot_adverse_selection(result, p / "adverse_selection.png")


__all__ = [
    "plot_adverse_selection", "plot_inventory", "plot_pnl",
    "plot_prices", "plot_spread", "render_all",
]
