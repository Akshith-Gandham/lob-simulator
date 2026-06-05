from __future__ import annotations

import math
from typing import Literal

import numpy as np

try:
    import yfinance as yf
except ImportError as exc:
    raise ImportError("yfinance required: pip install yfinance") from exc


def _log_returns(prices: np.ndarray) -> np.ndarray:
    return np.diff(np.log(prices))


def _fit_gbm(log_rets: np.ndarray, dt: float) -> dict:
    sigma_period = float(np.std(log_rets, ddof=1))
    mu_period = float(np.mean(log_rets)) + 0.5 * sigma_period ** 2
    sigma = sigma_period / math.sqrt(dt)
    mu = mu_period / dt
    return {"kind": "gbm", "mu": round(mu, 6), "sigma": round(sigma, 6)}


def _fit_jump_diffusion(log_rets: np.ndarray, dt: float, z_threshold: float = 3.0) -> dict:
    sigma_all = float(np.std(log_rets, ddof=1))
    threshold = z_threshold * sigma_all

    jump_mask = np.abs(log_rets) > threshold
    n_jumps = int(jump_mask.sum())
    n = len(log_rets)

    if n_jumps < 2:
        return {**_fit_gbm(log_rets, dt), "note": "no significant jumps detected"}

    jump_rets = log_rets[jump_mask]
    diff_rets = log_rets[~jump_mask]

    sigma_diff = float(np.std(diff_rets, ddof=1)) / math.sqrt(dt)
    mu_diff = (float(np.mean(diff_rets)) + 0.5 * (sigma_diff * math.sqrt(dt)) ** 2) / dt

    # expected jumps per time unit
    jump_intensity = n_jumps / (n * dt)
    jump_mean = float(np.mean(jump_rets))
    jump_std = float(np.std(jump_rets, ddof=1))

    return {
        "kind": "jump",
        "mu": round(mu_diff, 6),
        "sigma": round(sigma_diff, 6),
        "jump_intensity": round(jump_intensity, 4),
        "jump_mean": round(jump_mean, 6),
        "jump_std": round(jump_std, 6),
    }


def calibrate_from_ticker(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
    process: Literal["gbm", "jump", "auto"] = "auto",
    dt: float = 1.0 / 252,
    z_threshold: float = 3.0,
) -> dict:
    hist = yf.Ticker(ticker).history(period=period, interval=interval)
    if hist.empty:
        raise ValueError(f"No data returned for ticker {ticker!r}")

    closes = hist["Close"].dropna().to_numpy(dtype=float)
    if len(closes) < 30:
        raise ValueError(f"Only {len(closes)} bars for {ticker!r}; need at least 30")

    log_rets = _log_returns(closes)
    kurtosis = float(
        np.mean((log_rets - np.mean(log_rets)) ** 4) / np.std(log_rets) ** 4
    )
    initial_price = float(closes[-1])

    if process == "gbm" or (process == "auto" and kurtosis <= 5.0):
        params = _fit_gbm(log_rets, dt)
    else:
        params = _fit_jump_diffusion(log_rets, dt, z_threshold=z_threshold)

    params["initial_price"] = round(initial_price, 4)
    params["_kurtosis"] = round(kurtosis, 3)
    params["_n_bars"] = len(closes)
    params["_ticker"] = ticker
    return params


def calibrate_from_csv(
    path: str,
    close_col: str = "Close",
    process: Literal["gbm", "jump", "auto"] = "auto",
    dt: float = 1.0 / 252,
) -> dict:
    import pandas as pd
    df = pd.read_csv(path)
    closes = df[close_col].dropna().to_numpy(dtype=float)
    log_rets = _log_returns(closes)
    kurtosis = float(
        np.mean((log_rets - np.mean(log_rets)) ** 4) / np.std(log_rets) ** 4
    )
    initial_price = float(closes[-1])

    if process == "gbm" or (process == "auto" and kurtosis <= 5.0):
        params = _fit_gbm(log_rets, dt)
    else:
        params = _fit_jump_diffusion(log_rets, dt)

    params["initial_price"] = round(initial_price, 4)
    params["_kurtosis"] = round(kurtosis, 3)
    return params


def fetch_price_series(
    ticker: str,
    period: str = "6mo",
    interval: str = "1d",
    normalize_to: float = 100.0,
) -> np.ndarray:
    hist = yf.Ticker(ticker).history(period=period, interval=interval)
    closes = hist["Close"].dropna().to_numpy(dtype=float)
    if len(closes) == 0:
        raise ValueError(f"No price data for {ticker!r}")
    scale = normalize_to / closes[0]
    return (closes * scale).astype(np.float64)


__all__ = [
    "calibrate_from_csv",
    "calibrate_from_ticker",
    "fetch_price_series",
]
