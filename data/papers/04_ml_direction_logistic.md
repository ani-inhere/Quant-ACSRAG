# Predicting Next-Day Return Direction with Regularized Logistic Regression

> QuantRAG test fixture. A synthetic research note describing a baseline machine learning classifier, written so that every parameter is stated exactly once and can be checked. It is not a published paper.

## Abstract

We describe a baseline supervised learning strategy that predicts whether the next daily return of an asset is positive. The model is an L2-regularized logistic regression on lagged returns, refit on a rolling window. It is intended as a benchmark that more complex models must beat.

## 1. Features and Labels

Let $P_t$ be the daily closing price and $r_t = \ln(P_t / P_{t-1})$ the daily log return. The feature vector on day $t$ contains the 5 most recent log returns, most recent first:

$$
x_t = \left(r_t, r_{t-1}, r_{t-2}, r_{t-3}, r_{t-4}\right) \in \mathbb{R}^5 \tag{1}
$$

The label is the direction of the next return:

$$
y_t = \mathbb{1}\left[r_{t+1} > 0\right] \tag{2}
$$

Features are standardized to zero mean and unit variance using statistics of the training window only.

## 2. Model

The predicted probability of an up move is

$$
p_t = \Pr\left(y_t = 1 \mid x_t\right) = \frac{1}{1 + \exp\left(-(w^\top \tilde{x}_t + b)\right)} \tag{3}
$$

where $\tilde{x}_t$ is the standardized feature vector. The weights minimize the L2-penalized log-loss

$$
\min_{w, b} \; \frac{1}{2} w^\top w + C \sum_{t} \left[-y_t \ln p_t - (1 - y_t) \ln(1 - p_t)\right] \tag{4}
$$

with inverse regularization strength $C = 1.0$.

## 3. Training Schedule

The model is trained on the most recent 252 labelled samples, a rolling training window of one trading year. It is refit every 21 trading days and the fitted model is used unchanged between refits. No prediction is made until 252 labelled samples are available. A labelled sample for day $t$ requires $r_{t+1}$ to be observed, so the most recent training label always lies strictly in the past.

## 4. Trading Rules

The position is set from the predicted probability in equation (3):

$$
\pi_t =
\begin{cases}
+1 & \text{if } p_t > 0.55 \\
-1 & \text{if } p_t < 0.45 \\
0 & \text{otherwise}
\end{cases} \tag{5}
$$

The band between 0.45 and 0.55 avoids trading on predictions that are indistinguishable from a coin flip.

## 5. Backtest Protocol

The prediction is made on the close of day $t$ and the position earns the return $r_{t+1}$. Position size is one unit of capital. Transaction costs are charged on every change of position.

## 6. Limitations

Daily return direction is close to unpredictable for liquid assets, so the edge, if any, is small and easily consumed by costs. Standardization and fitting must use the training window only, otherwise the backtest has look-ahead bias.
