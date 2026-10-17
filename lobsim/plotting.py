from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

if TYPE_CHECKING:
    from lobsim.backtest import BacktestResult


@contextmanager
def _figure(out_path: str | Path, figsize: tuple[float, float]) -> Iterator[Axes]:
    """Yield fresh axes; lay out, save and close the figure on exit."""
    fig, ax = plt.subplots(figsize=figsize)
    try:
        yield ax
        fig.tight_layout()
        fig.savefig(out_path, dpi=120)
    finally:
        plt.close(fig)


def _style(ax: Axes, title: str, ylabel: str | None = None, *,
           zero_line: bool = False) -> None:
    ax.set_title(title)
    ax.set_xlabel("step")
    if ylabel:
        ax.set_ylabel(ylabel)
    if zero_line:
        ax.axhline(0, color="black", lw=0.5)
    ax.grid(alpha=0.3)


def plot_pnl(result: "BacktestResult", out_path: str | Path) -> None:
    with _figure(out_path, (10, 4)) as ax:
        ax.plot(result.pnl_history, lw=0.8)
        _style(ax, "Mark-to-market P&L", "P&L", zero_line=True)


def plot_inventory(result: "BacktestResult", out_path: str | Path) -> None:
    with _figure(out_path, (10, 3)) as ax:
        ax.plot(result.inventory_history, lw=0.8, color="darkorange")
        _style(ax, "Inventory path", "inventory", zero_line=True)


def plot_prices(result: "BacktestResult", out_path: str | Path) -> None:
    with _figure(out_path, (10, 4)) as ax:
        ax.plot(result.mid_history, lw=0.6, label="mid")
        ax.plot(result.true_price_history, lw=0.6, alpha=0.7, label="true")
        _style(ax, "Mid vs true price")
        ax.legend()


def plot_spread(result: "BacktestResult", out_path: str | Path) -> None:
    with _figure(out_path, (10, 3)) as ax:
        ax.plot(result.quoted_spread_ticks, lw=0.6, color="green")
        _style(ax, "Best bid-ask spread (ticks)", "ticks")


def plot_adverse_selection(result: "BacktestResult", out_path: str | Path) -> None:
    data = result.adverse_selection
    if not data:
        with _figure(out_path, (6.4, 4.8)) as ax:
            ax.text(0.5, 0.5, "no AS data", ha="center")
        return
    horizons = sorted(next(iter(data.values())).keys())
    x = np.arange(len(horizons))
    width = 0.28
    with _figure(out_path, (8, 4)) as ax:
        for i, key in enumerate(("informed", "uninformed", "all")):
            ax.bar(x + (i - 1) * width, [data[key][h] for h in horizons], width,
                   label=key)
        ax.set_xticks(x)
        ax.set_xticklabels([str(h) for h in horizons])
        ax.set_xlabel("horizon (steps)")
        ax.set_ylabel("AS cost per fill")
        ax.set_title("Adverse-selection cost by counterparty type")
        ax.axhline(0, color="black", lw=0.5)
        ax.legend()
        ax.grid(alpha=0.3, axis="y")


def render_all(result: "BacktestResult", out_dir: str | Path) -> None:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    plot_pnl(result, p / "pnl.png")
    plot_inventory(result, p / "inventory.png")
    plot_prices(result, p / "prices.png")
    plot_spread(result, p / "spread.png")
    plot_adverse_selection(result, p / "adverse_selection.png")


__all__ = [
    "plot_adverse_selection", "plot_inventory", "plot_pnl",
    "plot_prices", "plot_spread", "render_all",
]
