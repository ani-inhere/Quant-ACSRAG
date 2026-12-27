from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quantrag.security import netguard  # noqa: E402

METHODS = {"single": "on_data", "portfolio": "on_bar"}


def load_module(path: str):
    spec = importlib.util.spec_from_file_location("generated_strategy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def strategy_class(module, method: str):
    for _, candidate in inspect.getmembers(module, inspect.isclass):
        if candidate.__module__ == module.__name__ and callable(getattr(candidate, method, None)):
            return candidate
    raise LookupError(f"no class in the generated code defines {method}()")


def synthetic_data(kind: str):
    from quantrag.backtest import synthetic

    if kind == "ou":
        return synthetic.ou_prices(), None
    if kind == "ar1":
        return synthetic.ar1_return_prices(), None
    if kind == "pair":
        prices = synthetic.cointegrated_pair()
        return prices, synthetic.business_days(len(prices))
    if kind == "trend":
        prices = synthetic.trending_assets()
        return prices, synthetic.business_days(len(prices))
    raise ValueError(f"unknown data kind {kind!r}")


def run(path: str, interface: str, data: str) -> dict:
    from quantrag.backtest.engine import run_backtest, run_portfolio_backtest

    netguard.enable()
    module = load_module(path)
    if interface == "import":
        classes = [name for name, c in inspect.getmembers(module, inspect.isclass) if c.__module__ == module.__name__]
        return {"ok": True, "mode": "import", "classes": classes}

    cls = strategy_class(module, METHODS[interface])
    prices, dates = synthetic_data(data)
    if interface == "single":
        result = run_backtest(cls(), prices)
    else:
        result = run_portfolio_backtest(cls(), prices, dates)
    return {
        "ok": True,
        "mode": "backtest",
        "class": cls.__name__,
        "data": data,
        "total_return": round(result.total_return, 4),
        "sharpe": round(result.sharpe, 3),
        "max_drawdown": round(result.max_drawdown, 4),
        "trades": result.n_trades,
    }


def main(argv: list[str]) -> int:
    try:
        outcome = run(*argv)
    except BaseException as exc:
        outcome = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=4)[-1500:]}
    outcome["blocked_network_attempts"] = len(netguard.blocked_attempts)
    print(json.dumps(outcome))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
