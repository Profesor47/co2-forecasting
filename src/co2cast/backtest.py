"""Rolling-origin evaluation (time-series cross-validation)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import S


def origins(index: pd.DatetimeIndex, first_year: int, last_year: int) -> list[pd.Timestamp]:
    """Forecast origins at the end of each December from first_year to last_year."""
    return [pd.Timestamp(f"{y}-12-01") for y in range(first_year, last_year + 1) if pd.Timestamp(f"{y}-12-01") in index]


def split(y: pd.Series, origin: pd.Timestamp, h: int) -> tuple[pd.Series, pd.Series]:
    """Training data up to and including ``origin``; test data for the next ``h`` months."""
    train = y[y.index <= origin]
    test = y[y.index > origin].iloc[:h]
    return train, test


def mase_scale(train: pd.Series) -> float:
    """In-sample MAE of the seasonal naive forecast (Hyndman and Koehler, 2006)."""
    v = train.to_numpy()
    return float(np.mean(np.abs(v[S:] - v[:-S])))


def run(y: pd.Series, models, origin_list, h: int) -> pd.DataFrame:
    rows = []
    for o in origin_list:
        train, test = split(y, o, h)
        scale = mase_scale(train)
        for m in models:
            fc = m.fit(train).predict(len(test))
            for k, (ts, actual) in enumerate(test.items()):
                r = {"origin": o, "model": getattr(m, "label", m.name), "horizon": k + 1, "date": ts,
                     "actual": actual, "forecast": fc.mean[k], "abs_err": abs(fc.mean[k] - actual),
                     "scaled_err": abs(fc.mean[k] - actual) / scale}
                for lvl in (80, 95):
                    if lvl in fc.lower:
                        r[f"cover{lvl}"] = float(fc.lower[lvl][k] <= actual <= fc.upper[lvl][k])
                        r[f"width{lvl}"] = float(fc.upper[lvl][k] - fc.lower[lvl][k])
                rows.append(r)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("model")
    out = pd.DataFrame({
        "MAE": g["abs_err"].mean(),
        "RMSE": g["abs_err"].apply(lambda e: float(np.sqrt((e ** 2).mean()))),
        "MASE": g["scaled_err"].mean(),
        "MAE_h1_12": df[df.horizon <= 12].groupby("model")["abs_err"].mean(),
        "MAE_h13_24": df[df.horizon > 12].groupby("model")["abs_err"].mean(),
    })
    for lvl in (80, 95):
        col = f"cover{lvl}"
        if col in df:
            out[f"coverage{lvl}"] = g[col].mean()
            out[f"width{lvl}"] = g[f"width{lvl}"].mean()
    return out.sort_values("MASE")
