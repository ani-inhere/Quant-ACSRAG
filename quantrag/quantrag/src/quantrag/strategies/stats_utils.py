from __future__ import annotations

import inspect
import math

import numpy as np

_MACKINNON_C = {
    0.01: (-3.43035, -6.5393, -16.786, -79.433),
    0.05: (-2.86154, -2.8903, -4.234, -40.040),
    0.10: (-2.56677, -1.5384, -2.809, 0.0),
}


def ols_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[0]), float(coef[1])


def _adf_tstat(y: np.ndarray, lags: int, maxlag: int) -> tuple[float, float, int]:
    dy = np.diff(y)
    rows = range(maxlag, len(dy))
    X = np.array([[1.0, y[t]] + [dy[t - i] for i in range(1, lags + 1)] for t in rows])
    target = dy[maxlag:]
    coef, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ coef
    nobs, k = X.shape
    sigma2 = float(resid @ resid) / (nobs - k)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    tstat = float(coef[1] / math.sqrt(cov[1, 1]))
    llf = -nobs / 2 * (math.log(2 * math.pi) + math.log(float(resid @ resid) / nobs) + 1)
    return tstat, -2 * llf + 2 * k, nobs


def adf_rejects_unit_root(series: np.ndarray, alpha: float = 0.05) -> bool:
    y = np.asarray(series, dtype=float)
    try:
        from statsmodels.tsa.stattools import adfuller

        options = {"result_object": False} if "result_object" in inspect.signature(adfuller).parameters else {}
        return bool(adfuller(y, regression="c", autolag="AIC", **options)[1] < alpha)
    except ImportError:
        pass

    key = next((k for k in _MACKINNON_C if math.isclose(k, alpha)), None)
    if key is None:
        raise ValueError("NumPy ADF fallback supports alpha in {0.01, 0.05, 0.10}; install statsmodels")

    maxlag = int(math.ceil(12 * (len(y) / 100) ** 0.25))
    maxlag = min(maxlag, len(y) // 2 - 3)
    best = min(range(maxlag + 1), key=lambda p: _adf_tstat(y, p, maxlag)[1])
    tstat, _, nobs = _adf_tstat(y, best, best)
    b0, b1, b2, b3 = _MACKINNON_C[key]
    critical = b0 + b1 / nobs + b2 / nobs**2 + b3 / nobs**3
    return tstat < critical
