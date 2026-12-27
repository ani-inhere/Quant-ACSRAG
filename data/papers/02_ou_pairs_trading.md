# Pairs Trading with an Ornstein-Uhlenbeck Spread Model

> QuantRAG test fixture. A synthetic research note built on textbook statistical-arbitrage methods, written so that every parameter is stated exactly once and can be checked. It is not a published paper.

## Abstract

We describe a statistical arbitrage strategy on a pair of cointegrated assets. The log-price spread is modelled as an Ornstein-Uhlenbeck process whose parameters are recovered from an autoregression. Trades are opened when the spread is far from its equilibrium level relative to its equilibrium standard deviation.

## 1. Spread Construction

Let $P^A_t$ and $P^B_t$ be the daily closing prices of the two assets. The hedge ratio $\beta$ is estimated by ordinary least squares over a formation window of 252 trading days:

$$
\ln P^A_t = \alpha + \beta \ln P^B_t + \varepsilon_t \tag{1}
$$

The spread is the residual log-price combination

$$
S_t = \ln P^A_t - \beta \ln P^B_t \tag{2}
$$

A pair is eligible only if an augmented Dickey-Fuller test on $S_t$ rejects a unit root at the 0.05 significance level over the formation window.

## 2. Ornstein-Uhlenbeck Dynamics

The spread is assumed to follow the mean-reverting stochastic differential equation

$$
dS_t = \theta \left(\mu - S_t\right) dt + \sigma \, dW_t \tag{3}
$$

where $\theta$ is the speed of mean reversion, $\mu$ the equilibrium level and $\sigma$ the instantaneous volatility. Sampled at a daily step $\Delta t$, equation (3) is an AR(1) process

$$
S_{t+1} = a + b S_t + \eta_t \tag{4}
$$

estimated by least squares. The Ornstein-Uhlenbeck parameters follow from the regression coefficients:

$$
\theta = -\frac{\ln b}{\Delta t}, \qquad \mu = \frac{a}{1 - b}, \qquad \sigma_{eq} = \sqrt{\frac{\operatorname{Var}(\eta_t)}{1 - b^2}} \tag{5}
$$

Here $\sigma_{eq}$ is the equilibrium standard deviation of the spread. The half-life of mean reversion, the expected time for a deviation to decay by half, is

$$
t_{1/2} = \frac{\ln 2}{\theta} \tag{6}
$$

Pairs with a half-life longer than 30 trading days are discarded because the capital is tied up for too long.

## 3. Trading Rules

Define the standardized spread, or s-score,

$$
s_t = \frac{S_t - \mu}{\sigma_{eq}} \tag{7}
$$

Entry. Short the spread (sell A, buy $\beta$ units of B) when $s_t > 1.5$. Buy the spread (buy A, sell $\beta$ units of B) when $s_t < -1.5$.

Exit. Close a short spread position when $s_t < 0.5$ and close a long spread position when $s_t > -0.5$.

The parameters $\beta$, $a$ and $b$ are re-estimated every 21 trading days using the most recent 252 observations.

## 4. Backtest Protocol

Both legs are executed at the same daily close. The position is dollar-neutral at entry when $\beta$ is close to one and is otherwise sized by the hedge ratio in equation (2). Transaction costs apply to both legs.

## 5. Limitations

Cointegration relationships break. The hedge ratio in equation (1) is estimated with error, and the AR(1) coefficient $b$ in equation (4) must satisfy $0 < b < 1$ for the parameters in equation (5) to be defined.
