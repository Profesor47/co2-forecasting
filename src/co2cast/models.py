"""Forecasting models with a common interface.

Every model is fitted on a monthly training series and returns a point
forecast for ``h`` months; models that support it also return 80 % and 95 %
prediction intervals.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

S = 12  # months per season


@dataclass
class Forecast:
    mean: np.ndarray
    lower: dict[int, np.ndarray] = field(default_factory=dict)   # level (80, 95) -> lower bound
    upper: dict[int, np.ndarray] = field(default_factory=dict)


class SeasonalNaive:
    name = "Seasonal naive"

    def fit(self, y: pd.Series):
        self.y = y.to_numpy()
        return self

    def predict(self, h: int) -> Forecast:
        last = self.y[-S:]
        return Forecast(np.array([last[i % S] for i in range(h)]))


class SeasonalNaiveDrift:
    """Last year's value plus the average year-on-year change of the last 3 years."""
    name = "Seasonal naive + drift"

    def fit(self, y: pd.Series):
        self.y = y.to_numpy()
        self.drift = (self.y[-S:] - self.y[-4 * S:-3 * S]).mean() / 3.0
        return self

    def predict(self, h: int) -> Forecast:
        last = self.y[-S:]
        return Forecast(np.array([last[i % S] + self.drift * (i // S + 1) for i in range(h)]))


class FourierRegression:
    """OLS on a quadratic trend and K annual harmonics."""
    name = "Trend + Fourier (OLS)"

    def __init__(self, k: int = 3):
        self.k = k

    def _X(self, t: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(t), t, t ** 2]
        for j in range(1, self.k + 1):
            cols += [np.sin(2 * np.pi * j * t / S), np.cos(2 * np.pi * j * t / S)]
        return np.column_stack(cols)

    def fit(self, y: pd.Series):
        self.n = len(y)
        t = np.arange(self.n, dtype=float)
        self.scale = self.n
        X = self._X(t / 1.0)
        X[:, 2] /= self.scale  # keep the quadratic column well conditioned
        self.beta, *_ = np.linalg.lstsq(X, y.to_numpy(), rcond=None)
        resid = y.to_numpy() - X @ self.beta
        self.sigma = resid.std(ddof=X.shape[1])
        return self

    def predict(self, h: int) -> Forecast:
        t = np.arange(self.n, self.n + h, dtype=float)
        X = self._X(t)
        X[:, 2] /= self.scale
        m = X @ self.beta
        f = Forecast(m)
        for lvl, z in ((80, 1.2816), (95, 1.96)):
            f.lower[lvl], f.upper[lvl] = m - z * self.sigma, m + z * self.sigma
        return f


class HoltWinters:
    name = "Holt-Winters (ETS)"

    def fit(self, y: pd.Series):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = ExponentialSmoothing(y.to_numpy(), trend="add", seasonal="add",
                                            seasonal_periods=S).fit(optimized=True)
        return self

    def predict(self, h: int) -> Forecast:
        m = self.res.forecast(h)
        sims = self.res.simulate(h, repetitions=1000, error="add", random_state=0)
        f = Forecast(np.asarray(m))
        for lvl in (80, 95):
            a = (100 - lvl) / 2
            f.lower[lvl] = np.percentile(sims, a, axis=1)
            f.upper[lvl] = np.percentile(sims, 100 - a, axis=1)
        return f


class SARIMA:
    name = "SARIMA"

    def __init__(self, order=(1, 1, 1), seasonal_order=(0, 1, 1, S)):
        self.order, self.seasonal_order = order, seasonal_order

    @staticmethod
    def select_order(y: pd.Series) -> tuple[tuple, tuple]:
        """Small AIC grid search; run once on the first training window."""
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        best = (np.inf, None, None)
        for p, q, P, Q in itertools.product([0, 1, 2], [0, 1, 2], [0, 1], [0, 1]):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = SARIMAX(y.to_numpy(), order=(p, 1, q), seasonal_order=(P, 1, Q, S)).fit(disp=False)
                if r.aic < best[0]:
                    best = (r.aic, (p, 1, q), (P, 1, Q, S))
            except Exception:
                continue
        return best[1], best[2]

    @property
    def label(self) -> str:
        return f"SARIMA{self.order}{self.seasonal_order[:3]}"

    def fit(self, y: pd.Series):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = SARIMAX(y.to_numpy(), order=self.order, seasonal_order=self.seasonal_order).fit(disp=False)
        return self

    def predict(self, h: int) -> Forecast:
        fc = self.res.get_forecast(h)
        f = Forecast(np.asarray(fc.predicted_mean))
        for lvl in (80, 95):
            ci = np.asarray(fc.conf_int(alpha=1 - lvl / 100))
            f.lower[lvl], f.upper[lvl] = ci[:, 0], ci[:, 1]
        return f


class GBMForecaster:
    """LightGBM with lag features, forecasting recursively one month at a time.

    ``target='level'`` learns the CO2 level directly; tree ensembles cannot
    extrapolate beyond the range seen in training, so this variant is
    expected to fail on a trending series. ``target='seasonal_diff'`` learns
    the year-on-year change y_t - y_{t-12} instead, which is stationary.
    """

    LAGS = (1, 2, 3, 6, 12, 13, 24)

    def __init__(self, target: str = "seasonal_diff", seed: int = 0):
        assert target in ("level", "seasonal_diff")
        self.target, self.seed = target, seed
        self.name = "LightGBM (levels)" if target == "level" else "LightGBM (year-on-year change)"

    def _series(self, y: np.ndarray) -> np.ndarray:
        return y if self.target == "level" else np.r_[np.full(S, np.nan), y[S:] - y[:-S]]

    def _features(self, z: np.ndarray, t: int, month: int) -> list[float]:
        return [z[t - l] for l in self.LAGS] + [np.sin(2 * np.pi * month / S), np.cos(2 * np.pi * month / S), month]

    def fit(self, y: pd.Series):
        import lightgbm as lgb
        self.y = y.to_numpy().astype(float)
        self.m0 = y.index[-1].month
        z = self._series(self.y)
        months = y.index.month.to_numpy()
        start = max(self.LAGS) + (S if self.target == "seasonal_diff" else 0)
        X = [self._features(z, t, months[t]) for t in range(start, len(z))]
        Y = z[start:]
        self.model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                       min_child_samples=10, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.9, random_state=self.seed, verbose=-1)
        self.model.fit(np.array(X), Y)
        return self

    def predict(self, h: int) -> Forecast:
        y = list(self.y)
        z = list(self._series(self.y))
        out = []
        for i in range(h):
            month = (self.m0 + i) % S + 1
            t = len(z)
            z.append(np.nan)
            zt = float(self.model.predict(np.array([self._features(np.array(z), t, month)]))[0])
            z[t] = zt
            yt = zt if self.target == "level" else y[t - S] + zt
            y.append(yt)
            out.append(yt)
        return Forecast(np.array(out))


def all_models(sarima_order=None) -> list:
    sar = SARIMA(*sarima_order) if sarima_order else SARIMA()
    return [SeasonalNaive(), SeasonalNaiveDrift(), FourierRegression(), HoltWinters(), sar,
            GBMForecaster("level"), GBMForecaster("seasonal_diff")]
