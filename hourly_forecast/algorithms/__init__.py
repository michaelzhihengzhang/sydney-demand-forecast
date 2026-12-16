"""Forecast methods sharing the same hourly feature matrix and training window."""

import pandas as pd
from threadpoolctl import threadpool_limits

from .boosting import histgb, lightgbm, xgboost
from .linear import ridge


# Keep the original forecast_mw and baseline_mw columns for existing callers.
LABELS = {
    "forecast": "HistGB",
    "baseline": "Same-hour baseline",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "ridge": "Hourly ridge",
}
# Methods from peaks.py, which forecast the size of the peak but no hourly values.
PEAK_LABELS = {
    "daily_peak": "Daily ridge (adjusted)",
    "daily_peak_raw": "Daily ridge (raw)",
}


def seasonal_naive(future):
    """Use the most recent available observation from the same hour one to four weeks ago."""
    return future[["lag_1w", "lag_2w", "lag_3w", "lag_4w"]].bfill(axis=1)["lag_1w"]


def predict_hourly(train_x, train_y, future, *, compare=False):
    """Fit fresh estimators for one issue date. No weights are shared across weeks."""
    models = {"forecast": histgb()}
    if compare:
        models.update(xgboost=xgboost(), lightgbm=lightgbm(), ridge=ridge())
    result = pd.DataFrame(index=future.index.rename("sydney_time"))
    with threadpool_limits(limits=1):
        for name, model in models.items():
            model.fit(train_x, train_y)
            result[f"{name}_mw"] = model.predict(future)
    result.insert(1, "baseline_mw", seasonal_naive(future))
    return result
