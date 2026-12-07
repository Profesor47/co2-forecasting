"""Loading, validation and resampling of the Mauna Loa CO2 record.

The weekly flask series (Keeling and Whorf, Scripps Institution of
Oceanography; public domain) ships with statsmodels, so no download is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def load_weekly() -> pd.Series:
    import statsmodels.api as sm
    s = sm.datasets.co2.load_pandas().data["co2"].astype(float)
    s.index = pd.DatetimeIndex(s.index, freq="W-SAT")
    s.name = "co2_ppm"
    return s


@dataclass
class QualityReport:
    n: int
    start: str
    end: str
    missing: int
    missing_pct: float
    gap_lengths: dict[int, int]       # gap length in weeks -> number of gaps
    longest_gap: int
    longest_gap_start: str
    duplicated_index: int
    irregular_steps: int
    out_of_range: int                 # values outside a physically plausible band
    robust_outliers: int              # |robust z| > 5 on the seasonal-difference series

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def gap_runs(s: pd.Series) -> pd.DataFrame:
    """One row per run of consecutive missing values: start, end, length."""
    na = s.isna().to_numpy()
    rows, i = [], 0
    while i < len(na):
        if na[i]:
            j = i
            while j + 1 < len(na) and na[j + 1]:
                j += 1
            rows.append((s.index[i], s.index[j], j - i + 1))
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(rows, columns=["start", "end", "length"])


def quality_report(s: pd.Series, plausible=(250.0, 450.0)) -> QualityReport:
    gaps = gap_runs(s)
    steps = s.index.to_series().diff().dropna()
    d = s.diff(52)
    mad = (d - d.median()).abs().median()
    rz = (d - d.median()) / (1.4826 * mad)
    longest = gaps.loc[gaps["length"].idxmax()] if len(gaps) else None
    return QualityReport(
        n=len(s), start=str(s.index[0].date()), end=str(s.index[-1].date()),
        missing=int(s.isna().sum()), missing_pct=round(100 * s.isna().mean(), 2),
        gap_lengths={int(k): int(v) for k, v in gaps["length"].value_counts().sort_index().items()},
        longest_gap=int(longest["length"]) if longest is not None else 0,
        longest_gap_start=str(longest["start"].date()) if longest is not None else "",
        duplicated_index=int(s.index.duplicated().sum()),
        irregular_steps=int((steps != pd.Timedelta(weeks=1)).sum()),
        out_of_range=int(((s < plausible[0]) | (s > plausible[1])).sum()),
        robust_outliers=int((rz.abs() > 5).sum()),
    )


def to_monthly(weekly_filled: pd.Series) -> pd.Series:
    """Calendar-month means of a gap-free weekly series."""
    m = weekly_filled.resample("MS").mean()
    m.name = "co2_ppm"
    return m
