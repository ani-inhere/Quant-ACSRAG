from __future__ import annotations

import math

import numpy as np
import pytest

from quantrag.backtest import synthetic as S
from quantrag.backtest.engine import run_portfolio_backtest
from quantrag.strategies.ou_pairs import OUPairsStrategy
from quantrag.strategies.stats_utils import adf_rejects_unit_root, ols_line
from quantrag.strategies.ts_momentum import TimeSeriesMomentum


class _Constant:
    def __init__(self, w):
        self.w = np.asarray(w, dtype=float)

    def on_bar(self, timestamp, prices):
        return self.w


def test_portfolio_engine_return_and_costs():
    prices = np.array([[100.0, 50.0], [110.0, 50.0], [110.0, 55.0]])
    result = run_portfolio_backtest(_Constant([0.5, -1.0]), prices)
    assert np.allclose(result.returns, [0.05, -0.10])
    assert result.n_trades == 1
    costly = run_portfolio_backtest(_Constant([0.5, -1.0]), prices, cost_bps=10.0)
    assert math.isclose(costly.returns[0], 0.05 - 1.5 * 10 / 10_000)


def test_portfolio_engine_rejects_nan_weights():
    with pytest.raises(ValueError):
        run_portfolio_backtest(_Constant([math.nan]), np.ones((3, 1)))


def test_ols_line_recovers_coefficients():
    x = np.linspace(0, 1, 50)
    assert np.allclose(ols_line(x, 0.3 + 2.0 * x), (0.3, 2.0))


def test_adf_size_and_power():
    assert all(adf_rejects_unit_root(S.ou_prices(n=252, theta=0.15, seed=s)) for s in range(20))
    false_rejections = sum(adf_rejects_unit_root(S.random_walk_prices(n=252, seed=s)) for s in range(200))
    assert false_rejections <= 20


def test_pairs_estimates_hedge_ratio_and_half_life():
    prices = S.cointegrated_pair()
    strategy = OUPairsStrategy()
    run_portfolio_backtest(strategy, prices)
    assert abs(strategy.beta - 1.2) < 0.2
    assert strategy.tradable and strategy.half_life < 30
    assert math.isclose(strategy.half_life, math.log(2) / strategy.theta)


def test_pairs_waits_for_formation_window_and_hedges_by_beta():
    strategy = OUPairsStrategy()
    result = run_portfolio_backtest(strategy, S.cointegrated_pair(n=600))
    assert all(not w.any() for w in result.positions[:251])
    active = [w for w in result.positions if w.any()]
    assert active
    for w in active:
        assert abs(w[0]) == 1.0 and np.sign(w[0]) == -np.sign(w[1])


def test_pairs_profits_on_cointegrated_pair_and_mostly_idles_otherwise():
    good = run_portfolio_backtest(OUPairsStrategy(), S.cointegrated_pair(), cost_bps=5.0)
    assert good.total_return > 0 and good.sharpe > 1.0
    bad = run_portfolio_backtest(OUPairsStrategy(), S.independent_pair())
    active_share = np.mean([w.any() for w in bad.positions])
    assert active_share < 0.2


def test_pairs_entry_and_exit_thresholds():
    s = OUPairsStrategy()
    s.fitted = s.tradable = True
    s.beta, s.mu, s.sigma_eq = 1.0, 0.0, 0.1
    s._log_b = [0.0] * 252

    def step(spread):
        s._log_a = [spread] * 252
        s._bars_since_fit = 0
        s._log_a.pop()
        s._log_b.pop()
        return s.on_bar(None, [math.exp(spread), 1.0])

    assert step(0.14).tolist() == [0.0, 0.0]
    assert step(0.16).tolist() == [-1.0, 1.0]
    assert step(0.06).tolist() == [-1.0, 1.0]
    assert step(0.04).tolist() == [0.0, 0.0]


def test_tsmom_hits_volatility_target_on_one_asset():
    prices = S.random_walk_assets(vols=(0.01,))
    result = run_portfolio_backtest(TimeSeriesMomentum(), prices, S.business_days(len(prices)))
    active = [r for r, w in zip(result.returns, result.positions) if w.any()]
    realized = float(np.std(active, ddof=1) * math.sqrt(261))
    assert 0.34 < realized < 0.46


def test_tsmom_rebalances_monthly_and_waits_twelve_months():
    prices = S.trending_assets()
    dates = S.business_days(len(prices))
    result = run_portfolio_backtest(TimeSeriesMomentum(), prices, dates)
    changes = [
        dates[i]
        for i in range(1, len(result.positions))
        if not np.array_equal(result.positions[i], result.positions[i - 1])
    ]
    first = next(i for i, w in enumerate(result.positions) if w.any())
    assert dates[first].to_period("M") - dates[0].to_period("M") == 12 * dates[0].to_period("M").freq
    assert all((d + S.pd.offsets.BDay(1)).month != d.month for d in changes)
    assert len(set(d.to_period("M") for d in changes)) == len(changes)


def test_tsmom_signal_is_sign_of_lookback_and_weights_scale_inverse_to_vol():
    prices = S.trending_assets()
    strategy = TimeSeriesMomentum()
    run_portfolio_backtest(strategy, prices, S.business_days(len(prices)))
    lookback = strategy._last_prices / strategy._month_end_prices[0] - 1
    w = strategy.weights
    assert np.array_equal(np.sign(w), np.sign(lookback))
    assert np.all(np.diff(np.abs(w)) < 0)


def test_tsmom_profits_on_trends_not_on_random_walks():
    dates = S.business_days(3000)
    trend = run_portfolio_backtest(TimeSeriesMomentum(), S.trending_assets(), dates)
    noise = run_portfolio_backtest(TimeSeriesMomentum(), S.random_walk_assets(), dates)
    assert trend.sharpe > 1.0 and noise.sharpe < trend.sharpe


@pytest.mark.parametrize(
    "factory,prices",
    [(OUPairsStrategy, S.cointegrated_pair(n=800)), (TimeSeriesMomentum, S.trending_assets(n=800))],
    ids=["pairs", "tsmom"],
)
def test_portfolio_strategies_have_no_look_ahead(factory, prices):
    dates = S.business_days(len(prices))
    full = run_portfolio_backtest(factory(), prices, dates).positions
    prefix = run_portfolio_backtest(factory(), prices[:600], dates[:600]).positions
    assert all(np.array_equal(a, b) for a, b in zip(full, prefix))
