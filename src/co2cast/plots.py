"""Figures for the README (matplotlib, saved as PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import gap_runs


def gap_spans(s: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    return [(r.start, r.end) for r in gap_runs(s).itertuples()]

PALETTE = {
    "Seasonal naive": "#adb5bd", "Seasonal naive + drift": "#868e96", "Trend + Fourier (OLS)": "#f59f00",
    "Holt-Winters (ETS)": "#1baf7a", "LightGBM (levels)": "#d6336c",
    "LightGBM (year-on-year change)": "#7048e8",
}
SARIMA_C = "#2a78d6"


def color(name: str) -> str:
    return SARIMA_C if name.startswith("SARIMA") else PALETTE.get(name, "#495057")


def series_with_gaps(weekly: pd.Series, filled: pd.Series, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    ax.plot(weekly.index, weekly, lw=0.8, color="#343a40")
    for s, e in gap_spans(weekly):
        ax.axvspan(s, e, color="#d6336c", alpha=0.35, lw=0)
    ax.set_title("Weekly CO2 at Mauna Loa, 1958-2001 (gaps in red)", fontsize=11)
    ax.set_ylabel("ppm")
    ax.grid(alpha=0.3)
    # zoom on the longest gap
    ax = axes[1]
    runs = gap_spans(weekly)
    s, e = max(runs, key=lambda r: r[1] - r[0])
    lo, hi = s - pd.Timedelta(weeks=40), e + pd.Timedelta(weeks=40)
    w = weekly[lo:hi]
    f = filled[lo:hi]
    ax.plot(w.index, w, "o", ms=3, color="#343a40", label="observed")
    ax.plot(f.index, f.where(weekly[lo:hi].isna()), "o", ms=3, color="#d6336c", label="imputed")
    ax.plot(f.index, f, lw=0.8, color="#d6336c", alpha=0.5)
    ax.set_title(f"Longest gap ({len(weekly[s:e])} weeks) filled", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "series_and_gaps.png", dpi=150)
    plt.close(fig)


def imputation_errors(df: pd.DataFrame, out: Path) -> None:
    order = df.groupby("method")["mae"].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(7, 3.2))
    data = [df[df.method == m]["mae"].to_numpy() for m in order]
    ax.boxplot(data, vert=False, tick_labels=list(order), widths=0.55,
               medianprops={"color": "#2a78d6", "lw": 2})
    ax.set_xlabel("MAE on artificially hidden weeks (ppm)")
    ax.set_title("Gap-filling accuracy (20 masking repeats)", fontsize=11)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(out / "imputation_errors.png", dpi=150)
    plt.close(fig)


def decomposition(monthly: pd.Series, out: Path) -> None:
    from statsmodels.tsa.seasonal import STL
    r = STL(monthly, period=12, robust=True).fit()
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for ax, (comp, lab) in zip(axes, [(r.trend, "trend (ppm)"), (r.seasonal, "seasonal (ppm)"), (r.resid, "remainder (ppm)")]):
        ax.plot(monthly.index, comp, lw=1, color="#2a78d6" if lab.startswith("trend") else "#343a40")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].set_title("STL decomposition of the monthly series", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "stl_decomposition.png", dpi=150)
    plt.close(fig)


def error_by_horizon(bt: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    g = bt.groupby(["model", "horizon"])["abs_err"].mean().unstack(0)
    for m in g.columns:
        ax.plot(g.index, g[m], lw=2.2 if m.startswith("SARIMA") else 1.5, color=color(m), label=m)
    ax.set_xlabel("forecast horizon (months)")
    ax.set_ylabel("mean absolute error (ppm)")
    ax.set_yscale("log")
    ax.set_title("Rolling-origin backtest, 15 origins (1985-1999)", fontsize=11)
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "error_by_horizon.png", dpi=150)
    plt.close(fig)


def final_forecast(monthly: pd.Series, fc, name: str, h_index: pd.DatetimeIndex, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    hist = monthly["1992":]
    ax.plot(hist.index, hist, color="#343a40", lw=1.4, label="observed (monthly mean)")
    ax.fill_between(h_index, fc.lower[95], fc.upper[95], color=SARIMA_C, alpha=0.15, lw=0, label="95 % interval")
    ax.fill_between(h_index, fc.lower[80], fc.upper[80], color=SARIMA_C, alpha=0.3, lw=0, label="80 % interval")
    ax.plot(h_index, fc.mean, color=SARIMA_C, lw=2, label=f"{name} forecast")
    ax.set_ylabel("CO2 (ppm)")
    ax.set_title("Forecast for 2002-2004 from data up to December 2001", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "forecast_2002_2004.png", dpi=150)
    plt.close(fig)
