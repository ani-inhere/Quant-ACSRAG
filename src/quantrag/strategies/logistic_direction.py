from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


class LogisticDirectionStrategy:
    def __init__(
        self,
        n_lags: int = 5,
        train_window: int = 252,
        refit_every: int = 21,
        long_threshold: float = 0.55,
        short_threshold: float = 0.45,
        C: float = 1.0,
    ) -> None:
        self.n_lags = n_lags
        self.train_window = train_window
        self.refit_every = refit_every
        self.long_threshold = long_threshold
        self.short_threshold = short_threshold
        self.C = C
        self._last_price: float | None = None
        self._returns: list[float] = []
        self._model: Pipeline | None = None
        self._bars_since_fit: int = 0
        self.position: int = 0

    def _training_set(self) -> tuple[np.ndarray, np.ndarray]:
        r = np.asarray(self._returns, dtype=float)
        last_feature_idx = range(self.n_lags - 1, len(r) - 1)
        X = np.array([r[s - self.n_lags + 1 : s + 1][::-1] for s in last_feature_idx])
        y = (r[self.n_lags :] > 0).astype(int)
        return X[-self.train_window :], y[-self.train_window :]

    def _fit(self) -> None:
        X, y = self._training_set()
        if y.min() == y.max():
            return
        model = make_pipeline(StandardScaler(), LogisticRegression(C=self.C))
        model.fit(X, y)
        self._model = model
        self._bars_since_fit = 0

    def predict_proba_up(self) -> float | None:
        if self._model is None:
            return None
        x = np.asarray(self._returns[-self.n_lags :], dtype=float)[::-1].reshape(1, -1)
        return float(self._model.predict_proba(x)[0, 1])

    def on_data(self, price: float) -> float:
        price = float(price)
        if self._last_price is not None:
            self._returns.append(float(np.log(price / self._last_price)))
            self._returns = self._returns[-(self.train_window + self.n_lags) :]
        self._last_price = price

        if len(self._returns) < self.train_window + self.n_lags:
            return 0.0

        if self._model is None or self._bars_since_fit >= self.refit_every:
            self._fit()
        self._bars_since_fit += 1

        p_up = self.predict_proba_up()
        if p_up is None:
            self.position = 0
        elif p_up > self.long_threshold:
            self.position = 1
        elif p_up < self.short_threshold:
            self.position = -1
        else:
            self.position = 0
        return float(self.position)

    next = on_data
