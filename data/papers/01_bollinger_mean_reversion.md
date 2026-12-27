# Z-Score Mean Reversion with Bollinger Bands on Daily Equity Prices

> QuantRAG test fixture. A synthetic research note built on a textbook method, written so that every parameter is stated exactly once and can be checked. It is not a published paper.

## Abstract

We study a single-asset mean-reversion rule that trades deviations of the closing price from its rolling mean, measured in units of rolling standard deviation. The rule is the classical Bollinger band construction expressed as a z-score. Positions are opened when the price is statistically stretched and closed when it returns to the mean.

## 1. Signal Construction

Let $P_t$ denote the daily closing price. The rolling mean over a lookback window of $N$ trading days is

$$
\mu_t = \frac{1}{N} \sum_{i=0}^{N-1} P_{t-i} \tag{1}
$$

and the rolling sample standard deviation over the same window is

$$
\sigma_t = \sqrt{\frac{1}{N-1} \sum_{i=0}^{N-1} \left(P_{t-i} - \mu_t\right)^2} \tag{2}
$$

The standardized deviation of price from its mean, the z-score, is

$$
z_t = \frac{P_t - \mu_t}{\sigma_t} \tag{3}
$$

Throughout this note the lookback window is fixed at $N = 20$ trading days. The window includes the current close $P_t$. No signal is produced until 20 closes are available, and no signal is produced when $\sigma_t$ is zero.

## 2. Trading Rules

The position $\pi_t \in \{-1, 0, +1\}$ is determined from the z-score in equation (3).

Entry. When flat, open a long position if $z_t < -2.0$ and open a short position if $z_t > 2.0$. These are the lower and upper Bollinger bands at 2.0 standard deviations.

Exit. Close a long position when $z_t \geq 0.0$ and close a short position when $z_t \leq 0.0$, that is, when price has reverted to the rolling mean.

Stop-loss. If $|z_t| > 3.5$ while a position is open, close the position. After a stop-loss no new position may be opened until the z-score has crossed 0.0 again.

$$
\pi_t =
\begin{cases}
+1 & \text{if flat and } z_t < -2.0 \\
-1 & \text{if flat and } z_t > 2.0 \\
0 & \text{if the exit or stop-loss condition holds} \\
\pi_{t-1} & \text{otherwise}
\end{cases} \tag{4}
$$

## 3. Backtest Protocol

Signals are computed on the close of day $t$ and the resulting position earns the close-to-close return from day $t$ to day $t+1$. Position size is one unit of capital, with no leverage and no pyramiding. Transaction costs are charged on every change of position.

## 4. Limitations

The rule assumes the price is locally stationary around its rolling mean. In persistent trends the z-score stays beyond the bands and the stop-loss in Section 2 is the only protection. The standard deviation in equation (2) is estimated from few observations and is noisy.
