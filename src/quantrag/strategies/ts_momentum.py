from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class TimeSeriesMomentum:
    def __init__(
        self,
        lookback_months: int = 12,
        vol_target: float = 0.40,
        com_days: float = 60.0,
        annualization: int = 261,
    ) -> None:
        self.lookback_months = lookback_months
        self.vol_target = vol_target
        self.delta = com_days / (1 + com_days)
        self.annualization = annualization

        self._last_prices: np.ndarray | None = None
        self._returns: list[np.ndarray] = []
        self._month_end_prices: list[np.ndarray] = []
        self._last_rebalance: pd.Period | None = None
        self.weights: np.ndarray | None = None

    def ex_ante_vol(self) -> np.ndarray:
        past = np.asarray(self._returns[:-1])[::-1]
        w = (1 - self.delta) * self.delta ** np.arange(len(past))
        w = w / w.sum()
        mean = w @ past
        variance = self.annualization * (w @ (past - mean) ** 2)
        return np.sqrt(variance)

    def _is_rebalance_day(self, timestamp: Any) -> bool:
        ts = pd.Timestamp(timestamp)
        month = ts.to_period("M")
        last_bday = (ts + pd.offsets.BDay(1)).month != ts.month
        missed = self._last_rebalance is not None and (month - self._last_rebalance).n > 1
        return (last_bday or missed) and month != self._last_rebalance

    def on_bar(self, timestamp: Any, prices: np.ndarray) -> np.ndarray:
        prices = np.asarray(prices, dtype=float)
        if self.weights is None:
            self.weights = np.zeros(len(prices))
        if self._last_prices is not None:
            self._returns.append(prices / self._last_prices - 1)
        self._last_prices = prices

        if not self._is_rebalance_day(timestamp):
            return self.weights

        self._last_rebalance = pd.Timestamp(timestamp).to_period("M")
        self._month_end_prices.append(prices)
        self._month_end_prices = self._month_end_prices[-(self.lookback_months + 1) :]
        if len(self._month_end_prices) <= self.lookback_months:
            return self.weights

        lookback_return = prices / self._month_end_prices[0] - 1
        signal = np.sign(lookback_return)
        sigma = self.ex_ante_vol()
        raw = np.divide(signal * self.vol_target, sigma, out=np.zeros_like(sigma), where=sigma > 0)
        self.weights = raw / len(prices)
        return self.weights

    next = on_bar
