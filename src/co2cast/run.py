"""Run the full pipeline: audit, impute, backtest, forecast, plot.

    python -m co2cast.run --out results --figures assets
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import backtest, plots
from .data import gap_runs, load_weekly, quality_report, to_monthly
from .impute import METHODS, masking_experiment
from .models import SARIMA, FourierRegression, HoltWinters, all_models

H = 24
FIRST_ORIGIN, LAST_ORIGIN = 1985, 1999


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    p.add_argument("--figures", default="assets")
    p.add_argument("--repeats", type=int, default=20)
    a = p.parse_args()
    out, fig = Path(a.out), Path(a.figures)
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. audit
    weekly = load_weekly()
    rep = quality_report(weekly)
    (out / "quality_report.json").write_text(json.dumps(rep.as_dict(), indent=2))
    print("quality:", rep.as_dict())

    # 2. choose a gap-filling method on artificially hidden data
    lengths = gap_runs(weekly)["length"].tolist()
    imp = masking_experiment(weekly, lengths, repeats=a.repeats)
    imp.to_csv(out / "imputation_experiment.csv", index=False)
    imp_sum = imp.groupby("method")[["mae", "rmse"]].agg(["mean", "std"]).sort_values(("mae", "mean"))
    imp_sum.to_csv(out / "imputation_summary.csv")
    best = imp_sum.index[0]
    print("imputation:\n", imp_sum.round(4))
    filled = METHODS[best](weekly)
    monthly = to_monthly(filled)
    monthly.to_csv(out / "co2_monthly_clean.csv")

    # 3. rolling-origin backtest
    first_train = monthly[monthly.index <= pd.Timestamp(f"{FIRST_ORIGIN}-12-01")]
    order, sorder = SARIMA.select_order(first_train)
    print("SARIMA order chosen by AIC on 1958-1985:", order, sorder)
    models = all_models((order, sorder))
    orig = backtest.origins(monthly.index, FIRST_ORIGIN, LAST_ORIGIN)
    bt = backtest.run(monthly, models, orig, H)
    bt.to_csv(out / "backtest_forecasts.csv", index=False)
    summary = backtest.summarize(bt)
    summary.to_csv(out / "backtest_summary.csv")
    print(summary.round(3))

    # 4. final forecast with the best model that gives intervals
    with_pi = [m for m in models if isinstance(m, (SARIMA, HoltWinters, FourierRegression))]
    best_pi = min(with_pi, key=lambda m: summary.loc[getattr(m, "label", m.name), "MASE"])
    fc = best_pi.fit(monthly).predict(36)
    h_index = pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(), periods=36, freq="MS")
    pd.DataFrame({"date": h_index, "mean": fc.mean, "lo80": fc.lower[80], "hi80": fc.upper[80],
                  "lo95": fc.lower[95], "hi95": fc.upper[95]}).to_csv(out / "forecast_2002_2004.csv", index=False)

    meta = {"imputation_method": best, "sarima_order": [order, sorder[:3]], "horizon_months": H,
            "origins": [str(o.date()) for o in orig], "final_model": getattr(best_pi, "label", best_pi.name),
            "runtime_min": round((time.time() - t0) / 60, 1)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))

    # 5. figures
    plots.series_with_gaps(weekly, filled, fig)
    plots.imputation_errors(imp, fig)
    plots.decomposition(monthly, fig)
    plots.error_by_horizon(bt, fig)
    plots.final_forecast(monthly, fc, meta["final_model"], h_index, fig)
    print("done:", meta)


if __name__ == "__main__":
    main()
