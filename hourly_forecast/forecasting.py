"""Sunday evening forecasts of Sydney's hourly operational demand."""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .algorithms import predict_hourly
from .features import FEATURES, ISSUE_HOUR, ZONE, build_features, issue_time


DATA = Path(__file__).resolve().parents[1] / "data" / "demand_raw.csv"
# Screening thresholds for this dataset. Neither rule establishes the cause of an anomaly.
PLAUSIBLE_MW = 20_000
SPIKE_MW = 1_800
RECENT_HOURS = 168
MIN_RECENT_HOURS = 84


def _next_visible(index):
    """Do not revise an issued history or a closed target week with a later reading."""
    return ~((index.day_of_week == 6) & index.hour.isin([ISSUE_HOUR - 1, 23]))


def _scale_errors(demand):
    """Include isolated plausible readings surrounded by out-of-scale values."""
    flagged = demand.abs().gt(PLAUSIBLE_MW)
    # A kW reading near zero looks ordinary on its own, so also flag an hour between two flagged ones.
    between = flagged.shift(1, fill_value=False) & flagged.shift(-1, fill_value=False)
    return flagged | (between & demand.notna() & _next_visible(demand.index))


def _spikes(demand):
    """Flag single hours that jump away from both neighbours. The latest hour cannot be checked yet."""
    before, after = demand - demand.shift(1), demand - demand.shift(-1)
    jump = (np.minimum(before, after) > SPIKE_MW) | (np.maximum(before, after) < -SPIKE_MW)
    return jump & _next_visible(demand.index)


def prepare_hourly(raw, *, convert_kw=False):
    """Align local hour starts and keep the source values alongside the training target.

    Readings with an impossible scale are left missing. Set ``convert_kw`` once the supplier confirms
    that they were recorded in kW. Single-hour spikes are replaced by the mean of their two neighbours.
    """
    timestamps = pd.DatetimeIndex(pd.to_datetime(raw["timestamp"]))
    if timestamps.empty or timestamps.hasnans or not timestamps.equals(timestamps.floor("h")):
        raise ValueError("Expected valid, on-the-hour Sydney timestamps.")
    # The two autumn 02:00 readings are assumed to be in physical clock order.
    local = timestamps.tz_localize(ZONE, ambiguous="infer")
    if not local.is_unique or not local.is_monotonic_increasing:
        raise ValueError("Expected chronological, unique physical hours.")
    values = raw.drop(columns="timestamp").copy()
    values.index = local
    hourly = values.asfreq("h")
    hourly["missing_row"] = ~hourly.index.isin(local)
    for column in ("demand_mw", "temp_c"):
        if column in hourly:
            hourly[column] = pd.to_numeric(hourly[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    # No tail clipping or imputation of outages.
    demand = hourly["demand_mw"]
    hourly["scale_error"] = _scale_errors(demand)
    scaled = demand.mask(hourly["scale_error"], demand / 1000 if convert_kw else np.nan)
    scaled = scaled.where(scaled.abs() <= PLAUSIBLE_MW)
    hourly["spike"] = _spikes(scaled)
    hourly["actual_mw"] = scaled.mask(hourly["spike"], (scaled.shift(1) + scaled.shift(-1)) / 2)
    return hourly


def load_demand(path=DATA, *, convert_kw=False):
    """Load the same cleaned target used by the report."""
    return prepare_hourly(pd.read_csv(path), convert_kw=convert_kw)["actual_mw"]


def daily_summary(hourly):
    """Summarise full Sydney days, keeping gaps in the date index for plotting."""
    local_day = hourly.index.normalize()
    bounds = pd.date_range(local_day.min(), local_day.max() + pd.DateOffset(days=1), freq="D")
    day = pd.DataFrame(index=bounds[:-1])
    day["expected_hours"] = (bounds[1:] - bounds[:-1]) // pd.Timedelta(hours=1)
    grouped = hourly.groupby(local_day)
    day["demand_hours"] = grouped["actual_mw"].count()
    day["temp_hours"] = grouped["temp_c"].count()
    day["temp_max_c"] = grouped["temp_c"].max().where(day.temp_hours == day.expected_hours)
    day["peak_mw"] = grouped["actual_mw"].max().where(day.demand_hours == day.expected_hours)
    valid = hourly["actual_mw"].dropna()
    peak_times = valid.groupby(valid.index.normalize()).idxmax()
    day["peak_time"] = peak_times.reindex(day.index).where(day.peak_mw.notna())
    day["peak_temp_c"] = hourly["temp_c"].reindex(day["peak_time"]).to_numpy()
    return day


def week_hours(monday):
    """Return all physical hour starts between two local Mondays."""
    start = pd.Timestamp(monday)
    if start.tzinfo is not None or start != start.normalize() or start.weekday() != 0:
        raise ValueError("Enter a local Monday as YYYY-MM-DD.")
    return pd.date_range(start, start + pd.Timedelta(days=7), inclusive="left", freq="h", tz=ZONE)


def _recent_gaps(demand, cutoff):
    """Count the hours missing from the last seven days before issue."""
    recent = pd.date_range(end=cutoff - pd.Timedelta(hours=1), periods=RECENT_HOURS, freq="h")
    return int(demand.reindex(recent).isna().sum())


def check_recent_hours(demand, monday):
    """Refuse a forecast without enough recent demand, and warn when only some hours are missing."""
    week_hours(monday)  # Reject anything other than a local Monday.
    missing = _recent_gaps(demand, issue_time(monday))
    if RECENT_HOURS - missing < MIN_RECENT_HOURS:
        raise ValueError(f"At least {MIN_RECENT_HOURS} of the {RECENT_HOURS} hours before issue must be available. "
                         "Check the input date and gaps.")
    if missing:
        warnings.warn(f"Degraded forecast: {missing} of the {RECENT_HOURS} hours before issue are missing.",
                      stacklevel=3)


def _predict(history, training_features, future, compare):
    train = history.dropna()
    if len(train) < 24 * 56:
        raise ValueError("At least eight weeks of hourly training observations are required.")
    return predict_hourly(training_features.loc[train.index, future.columns], train, future, compare=compare)


def forecast_week(demand, monday, training_features=None, *, temperature=None, feature_set=None, compare=False):
    """Fit one release from observations strictly before issue, including historical weather if supplied."""
    check_recent_hours(demand, monday)
    hours = week_hours(monday)
    cutoff = issue_time(monday)
    history = demand.loc[demand.index < cutoff]
    weather = None if temperature is None else temperature.loc[temperature.index < cutoff]
    if training_features is None:
        training_features = build_features(history, history.index, temperature=weather, feature_set=feature_set)
    future = build_features(history, hours, temperature=weather, feature_set=feature_set)
    return _predict(history, training_features, future, compare)


def backtest(demand, start="2024-01-01", end="2024-12-23", *, temperature=None, feature_set=None,
             return_skipped=False, compare=False):
    """Score complete target weeks, retaining eligible issues with partial recent history.

    Each row of the cached feature matrix uses its own historical Sunday cutoff.
    A method without a complete forecast is left blank only for the affected week.
    """
    features = build_features(demand, demand.index, temperature=temperature, feature_set=feature_set)
    rows = []
    skipped = []
    for monday in pd.date_range(start, end, freq="W-MON"):
        actual = demand.reindex(week_hours(monday))
        cutoff = issue_time(monday)
        if actual.isna().any():
            skipped.append((monday, "target", int(actual.isna().sum())))
            continue
        missing = _recent_gaps(demand, cutoff)
        if RECENT_HOURS - missing < MIN_RECENT_HOURS:
            skipped.append((monday, "history", missing))
            continue
        history = demand.loc[demand.index < cutoff]
        predictions = _predict(history, features, features.loc[actual.index], compare)
        row = {"monday": monday, "actual_mw": actual.max(), "actual_time": actual.idxmax(),
               "recent_missing_hours": missing}
        for column, series in predictions.items():
            method = column.removesuffix("_mw")
            complete = series.notna().all()
            row[f"{method}_mw"] = series.max() if complete else np.nan
            row[f"{method}_time"] = series.idxmax() if complete else pd.NaT
            row[f"{method}_hourly_mae"] = (actual - series).abs().mean() if complete else np.nan
        rows.append(row)
    if not rows:
        raise ValueError("No complete weeks to score in this period.")
    results = pd.DataFrame(rows).set_index("monday")
    for column in results.filter(regex="_time$"):
        # A method left blank in every week would otherwise lose the time zone.
        results[column] = pd.to_datetime(results[column], utc=True).dt.tz_convert(ZONE)
    if return_skipped:
        exclusions = pd.DataFrame(skipped, columns=["monday", "reason", "missing_hours"])
        return results, exclusions.set_index("monday")
    return results


def metrics(results, *, tolerance_pct=5.0):
    """Score peak magnitude and, where available, timing and the hourly curve.

    Peak accuracy is 100 minus MAPE, as in the reference project. Hit rate counts
    individual weeks inside the inclusive error band. Both omit missing pairs and
    zero actuals, which still contribute to MW errors when a forecast is available.
    """
    if not np.isfinite(tolerance_pct) or tolerance_pct < 0:
        raise ValueError("tolerance_pct must be a finite non-negative percentage.")
    magnitude = results["actual_mw"].abs().replace(0, np.nan)
    rows = {}
    for column in results.filter(regex="_mw$").columns.drop("actual_mw"):
        method = column.removesuffix("_mw")
        error = results["actual_mw"] - results[column]
        pct = (100 * error / magnitude).dropna()
        mape = pct.abs().mean()
        # Include both edges, allowing only floating-point noise at the boundary.
        hit = pct.abs().le(tolerance_pct) | np.isclose(pct.abs(), tolerance_pct, rtol=1e-12, atol=0)
        hourly = f"{method}_hourly_mae" in results
        timing = results[f"{method}_time"] - results["actual_time"] if hourly else None
        rows[method] = {
            "Weeks": error.count(),
            "Peak MAE (MW)": error.abs().mean(),
            "Peak MAPE (%)": mape,
            "Peak accuracy (%)": 100 - mape,
            "Relative weeks": len(pct),
            "Tolerance (%)": tolerance_pct,
            "Hit weeks": int(hit.sum()),
            "Hit rate (%)": 100 * hit.mean(),
            "Under beyond tolerance": int((~hit & pct.gt(0)).sum()),
            "Over beyond tolerance": int((~hit & pct.lt(0)).sum()),
            "Under weeks": int(error.gt(0).sum()),
            "Under rate (%)": error.dropna().gt(0).mean() * 100,
            "Max underprediction (MW)": error.clip(lower=0).max(),
            "Peak time MAE (h)": timing.abs().mean() / pd.Timedelta(hours=1) if hourly else np.nan,
            "Mean weekly hourly MAE (MW)": results[f"{method}_hourly_mae"].mean() if hourly else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")
