from __future__ import annotations

import numpy as np

from quantrag.backtest.engine import run_backtest
from quantrag.backtest.synthetic import ar1_return_prices, ou_prices, random_walk_prices
from quantrag.strategies.bollinger_mean_reversion import BollingerMeanReversion
from quantrag.strategies.logistic_direction import LogisticDirectionStrategy


def test_bollinger_zscore_matches_equations_1_to_3():
    prices = ou_prices(n=60)
    strategy = BollingerMeanReversion()
    for i, price in enumerate(prices):
        strategy.on_data(price)
        if i < 19:
            assert strategy.zscore() is None
    window = prices[-20:]
    expected = (window[-1] - window.mean()) / window.std(ddof=1)
    assert np.isclose(strategy.zscore(), expected)


def test_bollinger_rules_entry_exit_and_stop_lock():
    base = [100.0, 101.0] * 10
    strategy = BollingerMeanReversion()
    for price in base:
        assert strategy.on_data(price) == 0.0
    assert strategy.on_data(97.5) == 1.0
    assert strategy.on_data(101.0) == 0.0

    strategy = BollingerMeanReversion()
    for price in base:
        strategy.on_data(price)
    assert strategy.on_data(98.0) == 1.0
    assert strategy.on_data(90.0) == 0.0
    assert strategy._locked
    assert strategy.on_data(85.0) == 0.0


def test_bollinger_profits_on_mean_reverting_series_and_trades_both_sides():
    result = run_backtest(BollingerMeanReversion(), ou_prices())
    assert result.n_trades > 20
    assert {1.0, -1.0} <= set(result.positions)
    assert result.total_return > 0


def test_logistic_waits_for_252_labelled_samples_then_trades():
    prices = ar1_return_prices()
    strategy = LogisticDirectionStrategy()
    positions = [strategy.on_data(p) for p in prices]
    first_active = next(i for i, p in enumerate(positions) if p != 0.0)
    assert first_active >= 252 + 5
    assert strategy._model is not None


def test_logistic_learns_predictable_direction_but_not_noise():
    predictable = run_backtest(LogisticDirectionStrategy(), ar1_return_prices())
    assert predictable.total_return > 0 and predictable.sharpe > 1.0
    noise = run_backtest(LogisticDirectionStrategy(), random_walk_prices())
    assert noise.sharpe < predictable.sharpe


def test_strategies_have_no_look_ahead():
    for factory, prices in (
        (BollingerMeanReversion, ou_prices(n=700)),
        (LogisticDirectionStrategy, ar1_return_prices(n=700)),
    ):
        full = run_backtest(factory(), prices).positions
        prefix = run_backtest(factory(), prices[:500]).positions
        assert full[: len(prefix)] == prefix


def test_transaction_costs_reduce_returns():
    free = run_backtest(BollingerMeanReversion(), ou_prices())
    costly = run_backtest(BollingerMeanReversion(), ou_prices(), cost_bps=5.0)
    assert costly.total_return < free.total_return
