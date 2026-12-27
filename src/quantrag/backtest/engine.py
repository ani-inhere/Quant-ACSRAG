from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

TRADING_DAYS = 252


class SignalStrategy(Protocol):
    def on_data(self, price: float) -> float: ...


class PortfolioStrategy(Protocol):
    def on_bar(self, timestamp: Any, prices: np.ndarray) -> np.ndarray: ...


@dataclass
class BacktestResult:
    equity: list[float]
    positions: list[Any]
    returns: list[float]
    total_return: float
    sharpe: float
    max_drawdown: float
    n_trades: int

    def annualized_vol(self, periods: int = TRADING_DAYS) -> float:
        return float(np.std(self.returns, ddof=1) * math.sqrt(periods)) if len(self.returns) > 1 else 0.0


def _summarize(returns: list[float], positions: list[Any], n_trades: int) -> BacktestResult:
    equity = [1.0]
    for r in returns:
        equity.append(equity[-1] * (1.0 + r))

    mean = sum(returns) / len(returns) if returns else 0.0
    var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1) if len(returns) > 1 else 0.0
    sharpe = mean / math.sqrt(var) * math.sqrt(TRADING_DAYS) if var > 0 else 0.0

    peak, max_dd = equity[0], 0.0
    for value in equity:
        peak = max(peak, value)
        max_dd = max(max_dd, 1.0 - value / peak)

    return BacktestResult(equity, positions, returns, equity[-1] - 1.0, sharpe, max_dd, n_trades)


def run_backtest(strategy: SignalStrategy, prices: Sequence[float], cost_bps: float = 0.0) -> BacktestResult:
    positions: list[float] = []
    returns: list[float] = []
    position = 0.0
    n_trades = 0

    for t in range(len(prices) - 1):
        target = float(strategy.on_data(float(prices[t])))
        cost = abs(target - position) * cost_bps / 10_000.0
        if target != position:
            n_trades += 1
        position = target
        positions.append(position)
        returns.append(position * (prices[t + 1] / prices[t] - 1.0) - cost)

    return _summarize(returns, positions, n_trades)


def run_portfolio_backtest(
    strategy: PortfolioStrategy,
    prices: np.ndarray,
    timestamps: Sequence[Any] | None = None,
    cost_bps: float = 0.0,
) -> BacktestResult:
    prices = np.asarray(prices, dtype=float)
    if prices.ndim == 1:
        prices = prices.reshape(-1, 1)
    n_bars, n_assets = prices.shape
    if timestamps is None:
        timestamps = list(range(n_bars))
    if len(timestamps) != n_bars:
        raise ValueError("timestamps and prices must have the same length")

    weights = np.zeros(n_assets)
    positions: list[np.ndarray] = []
    returns: list[float] = []
    n_trades = 0

    for t in range(n_bars - 1):
        target = np.asarray(strategy.on_bar(timestamps[t], prices[t].copy()), dtype=float)
        target = target.reshape(n_assets)
        if not np.all(np.isfinite(target)):
            raise ValueError(f"non-finite weights at bar {t}: {target}")
        turnover = float(np.abs(target - weights).sum())
        if turnover > 0:
            n_trades += 1
        weights = target
        positions.append(weights.copy())
        asset_returns = prices[t + 1] / prices[t] - 1.0
        returns.append(float(asset_returns @ weights) - turnover * cost_bps / 10_000.0)

    return _summarize(returns, positions, n_trades)
