"""Gap-filling methods and a masking experiment to choose between them.

The true values inside real gaps are unknown, so methods are compared by
hiding observed values in artificial gaps whose lengths follow the real gap
distribution, filling them, and measuring the error.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

PERIOD = 52  # weeks per seasonal cycle (approximately 52.18)


def linear(s: pd.Series) -> pd.Series:
    return s.interpolate("linear", limit_direction="both")


def spline(s: pd.Series) -> pd.Series:
    return s.interpolate("cubicspline", limit_direction="both")


def forward_fill(s: pd.Series) -> pd.Series:
    return s.ffill().bfill()


def seasonal_linear(s: pd.Series) -> pd.Series:
    """Remove a smooth seasonal profile, interpolate the remainder linearly, add the profile back.

    The profile is the mean deviation from a centred 52-week moving average
    for each week of the year, estimated from observed values only.
    """
    tmp = s.interpolate("linear", limit_direction="both")
    trend = tmp.rolling(PERIOD, center=True, min_periods=PERIOD // 2).mean()
    week = np.clip((s.index.dayofyear.to_numpy() - 1) // 7, 0, 51)
    prof = (s - trend).groupby(week).mean()
    prof = prof - prof.mean()
    seas = pd.Series(prof.reindex(week).to_numpy(), index=s.index)
    return (s - seas).interpolate("linear", limit_direction="both") + seas


def kalman(s: pd.Series) -> pd.Series:
    """State-space smoothing: local linear trend plus a trigonometric seasonal
    component (3 harmonics), fitted by maximum likelihood with the gaps left
    as missing observations, then filled with the smoothed signal."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    y = s.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = UnobservedComponents(y, level="local linear trend",
                                   freq_seasonal=[{"period": 52.18, "harmonics": 3}])
        res = mod.fit(disp=False, maxiter=200)
    smoothed = res.smoother_results.smoothed_forecasts[0]
    out = s.copy()
    out[s.isna()] = smoothed[s.isna().to_numpy()]
    return out


METHODS = {
    "forward fill": forward_fill,
    "linear": linear,
    "cubic spline": spline,
    "seasonal + linear": seasonal_linear,
    "Kalman smoother": kalman,
}


def make_mask(s: pd.Series, gap_lengths: list[int], n_gaps: int, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask of artificial gaps placed only where data are observed,
    at least 4 weeks away from real gaps and from each other."""
    obs = s.notna().to_numpy()
    n = len(s)
    mask = np.zeros(n, bool)
    blocked = ~obs.copy()
    for _ in range(n_gaps):
        L = int(rng.choice(gap_lengths))
        for _ in range(500):
            i = int(rng.integers(8, n - L - 8))
            if not blocked[i - 4:i + L + 4].any():
                mask[i:i + L] = True
                blocked[i - 4:i + L + 4] = True
                break
    return mask


def masking_experiment(s: pd.Series, gap_lengths: list[int], repeats: int = 20, n_gaps: int = 40,
                       seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(repeats):
        mask = make_mask(s, gap_lengths, n_gaps, rng)
        hidden = s.copy()
        hidden[mask] = np.nan
        truth = s[mask]
        for name, fn in METHODS.items():
            est = fn(hidden)[mask]
            err = est - truth
            rows.append({"repeat": r, "method": name, "mae": float(err.abs().mean()),
                         "rmse": float(np.sqrt((err ** 2).mean())), "n": int(mask.sum())})
    return pd.DataFrame(rows)
