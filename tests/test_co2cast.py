import numpy as np
import pandas as pd
import pytest

from co2cast import backtest, impute
from co2cast.data import gap_runs, quality_report, to_monthly
from co2cast.models import S, GBMForecaster, SARIMA, SeasonalNaive, SeasonalNaiveDrift, FourierRegression


def synthetic_monthly(n_years=20, slope=0.12, amp=3.0, noise=0.1, seed=0) -> pd.Series:
    """Linear trend plus an annual cycle, similar in shape to the CO2 record."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_years * S)
    y = 315 + slope * t + amp * np.sin(2 * np.pi * t / S) + rng.normal(0, noise, len(t))
    return pd.Series(y, index=pd.date_range("1960-01-01", periods=len(t), freq="MS"))


def synthetic_weekly(n=520, seed=0) -> pd.Series:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = 320 + 0.025 * t + 3 * np.sin(2 * np.pi * t / 52.18) + rng.normal(0, 0.15, n)
    return pd.Series(y, index=pd.date_range("1970-01-03", periods=n, freq="W-SAT"))


# ---------------------------------------------------------------- data handling

def test_gap_runs_finds_each_run():
    s = pd.Series([1, np.nan, np.nan, 2, 3, np.nan, 4, np.nan, np.nan, np.nan],
                  index=pd.date_range("2000-01-01", periods=10, freq="W-SAT"), dtype=float)
    runs = gap_runs(s)
    assert runs["length"].tolist() == [2, 1, 3]
    assert runs["start"].iloc[0] == s.index[1] and runs["end"].iloc[2] == s.index[9]


def test_quality_report_counts():
    s = synthetic_weekly()
    s.iloc[[10, 11, 12, 200]] = np.nan
    s.iloc[300] = 900.0  # physically impossible value
    r = quality_report(s)
    assert r.missing == 4
    assert r.longest_gap == 3
    assert r.gap_lengths == {1: 1, 3: 1}
    assert r.out_of_range == 1
    assert r.duplicated_index == 0 and r.irregular_steps == 0


def test_to_monthly_is_calendar_mean():
    s = synthetic_weekly(n=60)
    m = to_monthly(s)
    jan = s[(s.index.year == 1970) & (s.index.month == 1)].mean()
    assert m.iloc[0] == pytest.approx(jan)
    assert m.index.freqstr == "MS"


# ---------------------------------------------------------------- imputation

def test_mask_avoids_real_gaps_and_keeps_spacing():
    s = synthetic_weekly()
    s.iloc[100:110] = np.nan
    mask = impute.make_mask(s, [1, 3, 5], n_gaps=15, rng=np.random.default_rng(0))
    assert mask.sum() > 0
    assert not (mask & s.isna().to_numpy()).any(), "artificial gaps must hide observed values only"
    # no artificial gap may touch a real gap
    assert not mask[96:114].any()


@pytest.mark.parametrize("name", list(impute.METHODS))
def test_every_method_fills_all_gaps(name):
    s = synthetic_weekly()
    s.iloc[[5, 6, 7, 250, 251, 400]] = np.nan
    out = impute.METHODS[name](s)
    assert out.notna().all()
    obs = s.notna()
    np.testing.assert_allclose(out[obs], s[obs])  # observed values untouched


def test_seasonal_method_beats_linear_on_seasonal_series():
    s = synthetic_weekly(n=780)
    df = impute.masking_experiment(s, gap_lengths=[8, 12, 16], repeats=3, n_gaps=10, seed=1)
    mae = df.groupby("method")["mae"].mean()
    assert mae["seasonal + linear"] < mae["linear"]
    assert mae["linear"] < mae["forward fill"]


# ---------------------------------------------------------------- backtest

def test_split_has_no_leakage():
    y = synthetic_monthly()
    origin = pd.Timestamp("1970-12-01")
    train, test = backtest.split(y, origin, h=24)
    assert train.index.max() == origin
    assert test.index.min() > origin
    assert len(test) == 24
    assert set(train.index).isdisjoint(test.index)


def test_models_only_see_training_data():
    """Changing the future must not change the forecast."""
    y = synthetic_monthly()
    origin = pd.Timestamp("1975-12-01")
    y2 = y.copy()
    y2[y2.index > origin] += 50.0
    for m in (SeasonalNaive(), SeasonalNaiveDrift(), FourierRegression()):
        a = m.fit(backtest.split(y, origin, 12)[0]).predict(12).mean
        b = m.fit(backtest.split(y2, origin, 12)[0]).predict(12).mean
        np.testing.assert_allclose(a, b)


def test_mase_scale_is_seasonal_naive_mae():
    y = synthetic_monthly(noise=0.0, amp=0.0, slope=0.1)
    assert backtest.mase_scale(y) == pytest.approx(0.1 * S)


def test_seasonal_naive_repeats_last_year():
    y = synthetic_monthly()
    f = SeasonalNaive().fit(y).predict(30).mean
    np.testing.assert_allclose(f[:12], y.iloc[-12:].to_numpy())
    np.testing.assert_allclose(f[12:24], y.iloc[-12:].to_numpy())


# ---------------------------------------------------------------- models

def test_tree_on_levels_cannot_extrapolate_trend():
    """A forest of regression trees predicts within the range of its training
    targets, so on a rising series its forecasts flatten out; modelling the
    year-on-year change avoids this."""
    pytest.importorskip("lightgbm")
    y = synthetic_monthly(n_years=25)
    level = GBMForecaster("level").fit(y).predict(36).mean
    diff = GBMForecaster("seasonal_diff").fit(y).predict(36).mean
    assert level.max() <= y.max() + 1e-6
    t = np.arange(len(y), len(y) + 36)
    truth = 315 + 0.12 * t + 3.0 * np.sin(2 * np.pi * t / S)
    assert np.abs(diff - truth).mean() < 0.5 * np.abs(level - truth).mean()


def test_sarima_intervals_are_nested_and_widen():
    y = synthetic_monthly(n_years=12)
    f = SARIMA((0, 1, 1), (0, 1, 1, S)).fit(y).predict(24)
    assert np.all(f.lower[95] <= f.lower[80]) and np.all(f.upper[80] <= f.upper[95])
    width = f.upper[95] - f.lower[95]
    assert width[-1] > width[0]
