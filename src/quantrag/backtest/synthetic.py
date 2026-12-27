from __future__ import annotations

import numpy as np
import pandas as pd


def business_days(n: int, start: str = "2010-01-04") -> pd.DatetimeIndex:
    return pd.bdate_range(start=start, periods=n)


def ou_prices(
    n: int = 2000, theta: float = 0.08, sigma: float = 1.0, level: float = 100.0, seed: int = 7
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = x[t - 1] - theta * x[t - 1] + sigma * rng.standard_normal()
    return level + x


def ar1_return_prices(
    n: int = 2500, phi: float = 0.25, sigma: float = 0.01, start: float = 100.0, seed: int = 11
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = phi * r[t - 1] + sigma * rng.standard_normal()
    return start * np.exp(np.cumsum(r))


def random_walk_prices(n: int = 2500, sigma: float = 0.01, start: float = 100.0, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(sigma * rng.standard_normal(n)))


def cointegrated_pair(
    n: int = 2000,
    beta: float = 1.2,
    alpha: float = 0.1,
    theta: float = 0.15,
    spread_sigma: float = 0.01,
    b_sigma: float = 0.01,
    seed: int = 21,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    log_b = np.log(50.0) + np.cumsum(b_sigma * rng.standard_normal(n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = spread[t - 1] * (1.0 - theta) + spread_sigma * rng.standard_normal()
    log_a = alpha + beta * log_b + spread
    return np.exp(np.column_stack([log_a, log_b]))


def independent_pair(n: int = 2000, seed: int = 22) -> np.ndarray:
    return np.column_stack([random_walk_prices(n, seed=seed), random_walk_prices(n, seed=seed + 1)])


def trending_assets(
    n: int = 3000,
    vols: tuple[float, ...] = (0.005, 0.01, 0.015, 0.02),
    drift_sharpe: float = 1.5,
    regime_days: int = 400,
    seed: int = 31,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = len(vols)
    sign = rng.choice([-1.0, 1.0], size=k)
    log_p = np.zeros((n, k))
    vols_arr = np.asarray(vols)
    drift = drift_sharpe * vols_arr / np.sqrt(252.0)
    for t in range(1, n):
        flips = rng.random(k) < 1.0 / regime_days
        sign = np.where(flips, -sign, sign)
        log_p[t] = log_p[t - 1] + sign * drift + vols_arr * rng.standard_normal(k)
    return 100.0 * np.exp(log_p)


def random_walk_assets(
    n: int = 3000, vols: tuple[float, ...] = (0.005, 0.01, 0.015, 0.02), seed: int = 41
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vols_arr = np.asarray(vols)
    return 100.0 * np.exp(np.cumsum(vols_arr * rng.standard_normal((n, len(vols))), axis=0))
