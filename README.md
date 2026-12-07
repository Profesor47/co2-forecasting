<h1 align="center">Mauna Loa CO<sub>2</sub>: gap filling and forecast evaluation</h1>

<p align="center">
  <b>A data-handling and forecasting study on 44 years of weekly CO<sub>2</sub> measurements: auditing the record, choosing a gap-filling method by experiment and comparing seven forecasters with rolling-origin backtesting</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-data%20handling-150458?logo=pandas&logoColor=white">
  <img alt="statsmodels" src="https://img.shields.io/badge/statsmodels-SARIMA%20%C2%B7%20ETS%20%C2%B7%20Kalman-4051b5">
  <img alt="LightGBM" src="https://img.shields.io/badge/LightGBM-gradient%20boosting-9acd32">
  <img alt="tests" src="https://github.com/Profesor47/co2-forecasting/actions/workflows/tests.yml/badge.svg">
</p>

---

The weekly flask record from Mauna Loa (Keeling and Whorf, Scripps Institution of Oceanography) runs from March 1958 to December 2001 and ships with statsmodels, so every number below can be reproduced offline with one command. The series looks simple: a rising trend with an annual cycle. It still raises the practical questions that most real time series raise. Values are missing and must be filled before anything else can happen, and the forecasting models have to be compared in a way that never lets them see the future.

<p align="center"><img src="assets/series_and_gaps.png" width="100%" alt="Weekly CO2 series with gaps marked, and the longest gap after filling"></p>

## Results at a glance

| Question | Answer from this study |
|---|---|
| How much data is missing? | 59 of 2,284 weeks (2.6 %), in 22 gaps; the longest lasts 18 weeks, from January 1964 |
| Which gap-filling method is most accurate? | A Kalman smoother on a structural time-series model, with a mean absolute error (MAE) of 0.28 ppm, against 0.42 ppm for linear interpolation |
| Which forecaster is most accurate over 24 months? | SARIMA(2,1,2)(0,1,1)<sub>12</sub>, MAE 0.63 ppm and MASE 0.51 |
| Can a gradient-boosted tree model compete? | Only after reframing: trained on levels it reaches MAE 1.68 ppm, trained on the year-on-year change it reaches 0.72 ppm |
| Are the prediction intervals trustworthy? | The SARIMA 95 % interval covers 90 % of outcomes; the OLS interval covers only 59 % |

## 1. Auditing the record

[`data.py`](src/co2cast/data.py) checks the series before it is used. The weekly index is regular (no duplicated or irregular time steps), every value lies inside a plausible physical band, and no point is flagged as an outlier by a robust z-score above 5 on the seasonally differenced series. The full report is in [`results/quality_report.json`](results/quality_report.json).

| Gap length (weeks) | 1 | 2 | 3 | 4 | 5 | 8 | 18 |
|---|---|---|---|---|---|---|---|
| Number of gaps | 14 | 2 | 2 | 1 | 1 | 1 | 1 |

## 2. Choosing a gap-filling method by experiment

The true values inside a real gap are unknown, so the methods cannot be scored there directly. [`impute.py`](src/co2cast/impute.py) therefore hides 40 stretches of observed data, with lengths drawn from the real gap distribution and placed at least four weeks from any real gap, fills them with each method and measures the error. The experiment is repeated 20 times with different random masks.

| Method | MAE (ppm) | RMSE (ppm) |
|---|---|---|
| **Kalman smoother** (local linear trend + 3 annual harmonics) | **0.281 ± 0.025** | **0.362 ± 0.033** |
| Seasonal profile + linear interpolation of the remainder | 0.306 ± 0.027 | 0.392 ± 0.039 |
| Linear interpolation | 0.419 ± 0.090 | 0.576 ± 0.149 |
| Cubic spline | 0.690 ± 0.227 | 0.981 ± 0.366 |
| Forward fill | 1.029 ± 0.282 | 1.467 ± 0.444 |

<p align="center"><img src="assets/imputation_errors.png" width="70%" alt="Distribution of gap-filling errors over 20 masking repeats"></p>

The two methods that model the seasonal cycle are clearly better than the generic ones. Across an 18-week gap the seasonal swing is several ppm, and a straight line between the gap's end points cannot follow it. The cubic spline is worse than linear interpolation, most likely because it overshoots at the edges of the longer gaps. The Kalman smoother was used for everything that follows; the right-hand panel of the figure above shows how it fills the 18-week gap.

## 3. Forecast evaluation

The filled weekly series was averaged to calendar months. Each model then forecast 24 months ahead from 15 origins, every December from 1985 to 1999, using only the data up to that origin ([`backtest.py`](src/co2cast/backtest.py)). The SARIMA order was chosen once by AIC on the first training window (1958 to 1985) and then held fixed, so that no later data influenced the choice. MASE divides the error by the in-sample error of the seasonal naive forecast (Hyndman and Koehler, 2006), which makes values below 1 better than that benchmark.

| Model | MAE | RMSE | MASE | MAE, months 1-12 | MAE, months 13-24 | 80 % coverage | 95 % coverage |
|---|---|---|---|---|---|---|---|
| **SARIMA(2,1,2)(0,1,1)<sub>12</sub>** | **0.625** | **0.771** | **0.513** | **0.444** | **0.807** | 0.66 | 0.90 |
| Holt-Winters (additive ETS) | 0.664 | 0.824 | 0.547 | 0.456 | 0.872 | 0.74 | 0.93 |
| LightGBM on year-on-year change | 0.717 | 0.904 | 0.589 | 0.533 | 0.900 | - | - |
| Seasonal naive + drift | 0.874 | 1.029 | 0.716 | 0.691 | 1.057 | - | - |
| Quadratic trend + Fourier terms (OLS) | 1.129 | 1.390 | 0.921 | 1.014 | 1.243 | 0.39 | 0.59 |
| LightGBM on levels | 1.676 | 2.120 | 1.376 | 1.188 | 2.165 | - | - |
| Seasonal naive | 2.361 | 2.628 | 1.941 | 1.568 | 3.153 | - | - |

Errors are in ppm. Coverage is the share of actual values that fell inside the prediction interval; a well-calibrated 95 % interval should contain about 95 % of them.

<p align="center"><img src="assets/error_by_horizon.png" width="85%" alt="Mean absolute error by forecast horizon for each model"></p>

**Why the tree model needs reframing.** A regression tree predicts the average of training targets that fall in a leaf, so a tree ensemble can never forecast a value above the largest one it has seen. CO<sub>2</sub> rises every year, which means the next year is always outside the training range. Trained on levels, LightGBM is therefore worse than seasonal naive with drift. Trained on the year-on-year change y<sub>t</sub> − y<sub>t−12</sub>, which is roughly stationary, the same model with the same lag features becomes the third-best forecaster and has the lowest error at 4 of the 15 origins. A unit test ([`tests/test_co2cast.py`](tests/test_co2cast.py)) checks this property on synthetic data.

**Why the OLS intervals are too narrow.** The OLS interval assumes independent residuals, whereas the residuals around a fitted trend are strongly autocorrelated and the trend itself drifts. Its 95 % interval contains only 59 % of outcomes. SARIMA and Holt-Winters model the dependence and come much closer to the nominal level, although both remain slightly overconfident at 90 % and 93 %.

No single model wins at every origin: SARIMA has the lowest 24-month error at 6 origins, LightGBM on changes at 4 and the OLS model at 3. This is a reason to look at the whole backtest and not at a single train/test split.

<p align="center"><img src="assets/stl_decomposition.png" width="85%" alt="STL decomposition into trend, seasonal and remainder components"></p>

## 4. Forecast for 2002-2004

The best model with prediction intervals (SARIMA) was refitted on all data up to December 2001 and used to forecast 36 months ahead. The values are in [`results/forecast_2002_2004.csv`](results/forecast_2002_2004.csv).

<p align="center"><img src="assets/forecast_2002_2004.png" width="85%" alt="Three-year SARIMA forecast with 80 and 95 percent intervals"></p>

## Reproducing

```bash
pip install -r requirements.txt
cd src
python -m co2cast.run --out ../results --figures ../assets     # about 13 minutes on a laptop CPU
cd .. && PYTHONPATH=src pytest -q tests                          # 16 tests
```

## Layout

```text
src/co2cast/
  data.py       loading, quality report, gap detection, monthly aggregation
  impute.py     five gap-filling methods and the masking experiment
  models.py     seven forecasters behind one fit/predict interface
  backtest.py   rolling-origin evaluation, MASE scaling, interval coverage
  plots.py      figures used in this README
  run.py        the full pipeline
tests/          leakage, masking, gap detection, model properties
results/        every number quoted above, as CSV and JSON
```

## Limitations

The data end in 2001, and the record has been extended since by NOAA; this study uses the bundled series so that it runs without a download. Only one SARIMA order was tried in the backtest, and the LightGBM settings were not tuned, so the ranking between the top three models should be read as approximate. The 15 forecast origins overlap in their test periods, which makes the per-origin errors correlated and the differences between close models less certain than the table suggests.

## References

- Keeling, C. D. and Whorf, T. P. Atmospheric CO<sub>2</sub> records from sites in the SIO air sampling network. Scripps Institution of Oceanography.
- Hyndman, R. J. and Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679-688.
- Durbin, J. and Koopman, S. J. (2012). *Time Series Analysis by State Space Methods*. Oxford University Press.
