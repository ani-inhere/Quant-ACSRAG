from __future__ import annotations

import math
from typing import Any

import numpy as np

from quantrag.strategies.stats_utils import adf_rejects_unit_root, ols_line


class OUPairsStrategy:
    def __init__(
        self,
        formation_window: int = 252,
        refit_every: int = 21,
        entry_s: float = 1.5,
        exit_s: float = 0.5,
        max_half_life: float = 30.0,
        adf_alpha: float = 0.05,
        dt: float = 1.0,
    ) -> None:
        self.formation_window = formation_window
        self.refit_every = refit_every
        self.entry_s = entry_s
        self.exit_s = exit_s
        self.max_half_life = max_half_life
        self.adf_alpha = adf_alpha
        self.dt = dt

        self._log_a: list[float] = []
        self._log_b: list[float] = []
        self._bars_since_fit: int = 0
        self.fitted: bool = False
        self.tradable: bool = False
        self.beta: float = math.nan
        self.mu: float = math.nan
        self.sigma_eq: float = math.nan
        self.theta: float = math.nan
        self.half_life: float = math.inf
        self.position: int = 0

    def _fit(self) -> None:
        log_a = np.asarray(self._log_a[-self.formation_window :])
        log_b = np.asarray(self._log_b[-self.formation_window :])
        _, beta = ols_line(log_b, log_a)
        spread = log_a - beta * log_b
        a, b = ols_line(spread[:-1], spread[1:])

        self.beta = beta
        self.fitted = True
        self._bars_since_fit = 0
        if not 0 < b < 1:
            self.tradable = False
            return
        eta = spread[1:] - (a + b * spread[:-1])
        self.theta = -math.log(b) / self.dt
        self.mu = a / (1 - b)
        self.sigma_eq = math.sqrt(float(np.var(eta, ddof=1)) / (1 - b**2))
        self.half_life = math.log(2) / self.theta
        self.tradable = adf_rejects_unit_root(spread, self.adf_alpha) and self.half_life <= self.max_half_life

    def s_score(self) -> float | None:
        if not self.fitted or not self.tradable:
            return None
        spread = self._log_a[-1] - self.beta * self._log_b[-1]
        return (spread - self.mu) / self.sigma_eq

    def on_bar(self, timestamp: Any, prices: np.ndarray) -> np.ndarray:
        price_a, price_b = (float(p) for p in prices)
        self._log_a.append(math.log(price_a))
        self._log_b.append(math.log(price_b))
        self._log_a = self._log_a[-self.formation_window :]
        self._log_b = self._log_b[-self.formation_window :]

        if len(self._log_a) < self.formation_window:
            return np.zeros(len(prices))
        if not self.fitted or self._bars_since_fit >= self.refit_every:
            self._fit()
        self._bars_since_fit += 1

        s = self.s_score()
        if s is None:
            self.position = 0
        elif self.position == 0:
            if s > self.entry_s:
                self.position = -1
            elif s < -self.entry_s:
                self.position = 1
        elif self.position == -1 and s < self.exit_s or self.position == 1 and s > -self.exit_s:
            self.position = 0

        return self.position * np.array([1.0, -self.beta])

    next = on_bar
