from __future__ import annotations

from collections import deque

import numpy as np


class BollingerMeanReversion:
    def __init__(
        self,
        window: int = 20,
        entry_z: float = 2.0,
        exit_z: float = 0.0,
        stop_z: float = 3.5,
    ) -> None:
        self.window = window
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self._prices: deque[float] = deque(maxlen=window)
        self._prev_z: float | None = None
        self._locked: bool = False
        self.position: int = 0

    def zscore(self) -> float | None:
        if len(self._prices) < self.window:
            return None
        window = np.asarray(self._prices, dtype=float)
        sigma = float(window.std(ddof=1))
        if sigma == 0:
            return None
        return float((window[-1] - window.mean()) / sigma)

    def on_data(self, price: float) -> float:
        self._prices.append(float(price))
        z = self.zscore()
        if z is None:
            return float(self.position)

        crossed = self._prev_z is not None and (self._prev_z - self.exit_z) * (z - self.exit_z) <= 0

        if self.position != 0:
            if abs(z) > self.stop_z:
                self.position = 0
                self._locked = True
            elif (self.position > 0 and z >= self.exit_z) or (self.position < 0 and z <= self.exit_z):
                self.position = 0
        elif self._locked:
            if crossed:
                self._locked = False
        elif z < -self.entry_z:
            self.position = 1
        elif z > self.entry_z:
            self.position = -1

        self._prev_z = z
        return float(self.position)

    next = on_data
