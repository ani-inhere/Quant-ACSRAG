# Volatility-Scaled Time Series Momentum

> QuantRAG test fixture. A synthetic research note in the style of the trend-following literature, written so that every parameter is stated exactly once and can be checked. It is not a published paper.

## Abstract

Time series momentum trades each instrument on the sign of its own past excess return, in contrast to cross-sectional momentum, which ranks instruments against each other. Positions are scaled inversely to ex-ante volatility so that each instrument contributes comparable risk.

## 1. Momentum Signal

Let $r_{t-12,t}$ be the cumulative excess return of an instrument over the past 12 months, measured at the end of month $t$. The trend signal is its sign:

$$
\operatorname{signal}_t = \operatorname{sign}\left(r_{t-12,t}\right) \tag{1}
$$

A positive lookback return gives a long position and a negative lookback return gives a short position. The lookback period is 12 months and the holding period is 1 month.

## 2. Ex-Ante Volatility Estimate

The annualized ex-ante variance is an exponentially weighted moving average of squared daily returns:

$$
\sigma_t^2 = 261 \sum_{i=0}^{\infty} (1 - \delta)\, \delta^i \left(r_{t-1-i} - \bar{r}_t\right)^2 \tag{2}
$$

where $r_t$ is the daily return, $\bar{r}_t$ is the exponentially weighted average return computed with the same weights, and the factor 261 annualizes the daily variance. The decay parameter $\delta$ is chosen so that the center of mass of the weights is 60 days:

$$
\frac{\delta}{1 - \delta} = 60 \tag{3}
$$

The estimate uses returns up to day $t-1$ only, so it is known before the position for the next period is set.

## 3. Position Sizing

Each position is scaled to a constant annualized volatility target of 40%:

$$
w_t = \operatorname{signal}_t \times \frac{0.40}{\sigma_t} \tag{4}
$$

The return of the strategy on one instrument over the next month is therefore

$$
r^{TSMOM}_{t,t+1} = \operatorname{sign}\left(r_{t-12,t}\right) \frac{0.40}{\sigma_t}\, r_{t,t+1} \tag{5}
$$

Leverage is higher for quiet instruments and lower for volatile ones.

## 4. Backtest Protocol

Positions are rebalanced at the end of every month. The portfolio return is the equal-weighted average of equation (5) across all instruments available at that date. Transaction costs are charged on the change in $w_t$.

## 5. Limitations

The strategy loses money in sharp trend reversals, and the volatility scaling in equation (4) increases leverage precisely after calm periods.
