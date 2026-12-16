"""Calendar and historical weather inputs known at the Sunday issue of each target week."""

import numpy as np
import pandas as pd
from pandas.tseries.offsets import Easter, WeekOfMonth

ZONE = "Australia/Sydney"
ISSUE_HOUR = 22
HOT_C, COLD_C = 22, 16

BASE_FEATURES = ["hour", "weekday", "weekend", "year_sin", "year_cos",
                 "lag_1w", "lag_2w", "lag_3w", "lag_4w"]
TEMPERATURES = ["temp_max_1w", "temp_max_2d", "temp_min_2d", "temp_mean_2d"]
DEGREES = [f"{field}_{side}" for field in TEMPERATURES for side in ("hot", "cold")]
TEMP_LAGS = [f"temp_lag_{weeks}w" for weeks in range(1, 5)]
HOLIDAY_FLAGS = ["holiday", "holiday_1w"]

# Keep feature order stable. The weather step reproduces the original 12-input experiment.
FEATURE_SETS = {"base": BASE_FEATURES}
FEATURE_SETS["levels"] = FEATURE_SETS["base"] + TEMPERATURES
FEATURE_SETS["weather"] = FEATURE_SETS["levels"] + DEGREES
FEATURE_SETS["lags"] = FEATURE_SETS["weather"] + TEMP_LAGS
FEATURE_SETS["trend"] = FEATURE_SETS["lags"] + ["temp_change_24h"]
FEATURE_SETS["full"] = FEATURE_SETS["trend"] + HOLIDAY_FLAGS
DEFAULT_FEATURE_SET = "full"
FEATURES = FEATURE_SETS[DEFAULT_FEATURE_SET]


def issue_time(monday):
    return (pd.Timestamp(monday) - pd.Timedelta(hours=24 - ISSUE_HOUR)).tz_localize(ZONE)


def nsw_holidays(years):
    """Regular New South Wales public holidays with weekend substitutes. One-off holidays are not included."""
    days = set()
    for year in years:
        start = pd.Timestamp(year, 1, 1)
        easter = start + Easter()
        fixed = [pd.Timestamp(year, month, day) for month, day in [(1, 1), (1, 26), (12, 25), (12, 26)]]
        days.update(fixed)
        days.update(easter + pd.Timedelta(days=shift) for shift in (-2, -1, 0, 1))
        days.add(pd.Timestamp(year, 4, 25))
        days.add(pd.Timestamp(year, 5, 31) + WeekOfMonth(week=1, weekday=0))
        days.add(pd.Timestamp(year, 9, 30) + WeekOfMonth(week=0, weekday=0))
        for day in fixed:
            if day.day_of_week >= 5:
                while day.day_of_week >= 5 or day in days:
                    day += pd.Timedelta(days=1)
                days.add(day)
    return pd.DatetimeIndex(sorted(days))


def holiday_features(days):
    """Use only the target date and regular NSW holiday rules."""
    holidays = nsw_holidays(range(days.min().year - 1, days.max().year + 1))
    return pd.DataFrame({
        "holiday": days.isin(holidays).astype(float),
        "holiday_1w": (days - pd.Timedelta(weeks=1)).isin(holidays).astype(float),
    }, index=days)


def _weather_at_issue(temperature, monday, include_trend):
    """Take the last 48 physical hours, omitting windows with less than half their data."""
    cutoff = issue_time(monday)
    window = pd.date_range(end=cutoff - pd.Timedelta(hours=1), periods=48, freq="h")
    recent = temperature.reindex(window)
    valid = recent if recent.count() >= 24 else recent.iloc[:0]
    stats = {"temp_max_2d": valid.max(), "temp_min_2d": valid.min(), "temp_mean_2d": valid.mean()}
    if include_trend:
        first, last = recent.iloc[:24], recent.iloc[24:]
        enough = min(first.count(), last.count()) >= 12
        stats["temp_change_24h"] = last.mean() - first.mean() if enough else np.nan
    return stats


def temperature_features(temperature, days, *, include_trend=False):
    """One row per local date, shared by the hourly and daily models."""
    monday = days - pd.to_timedelta(days.day_of_week, unit="D")
    issued = {start: _weather_at_issue(temperature, start, include_trend) for start in monday.unique()}
    # Week-old Sunday maxima must ignore the hours starting at or after issue.
    local = temperature.index
    visible = temperature[(local.day_of_week != 6) | (local.hour < ISSUE_HOUR)]
    maxima = visible.groupby(visible.index.tz_localize(None).normalize()).max()
    frame = pd.DataFrame.from_dict(issued, orient="index").reindex(monday).set_axis(days)
    frame["temp_max_1w"] = maxima.reindex(days - pd.Timedelta(weeks=1)).to_numpy()
    for key in TEMPERATURES:
        frame[f"{key}_hot"] = (frame[key] - HOT_C).clip(lower=0)
        frame[f"{key}_cold"] = (COLD_C - frame[key]).clip(lower=0)
    fields = TEMPERATURES + DEGREES + (["temp_change_24h"] if include_trend else [])
    return frame[fields]


def _lags(series, local, cutoff, prefix):
    """Match the previous four local clock times, averaging a repeated DST hour only in history."""
    wall = series.groupby(series.index.tz_localize(None)).mean()
    lags = {}
    for weeks in range(1, 5):
        source = local - pd.Timedelta(weeks=weeks)
        lags[f"{prefix}{weeks}w"] = np.where(source < cutoff, wall.reindex(source).to_numpy(), np.nan)
    return lags


def build_features(demand, hours, *, temperature=None, feature_set=None):
    """Reconstruct each hourly row at its own issue. Demand-only calls retain the nine original inputs."""
    if feature_set is None:
        feature_set = "base" if temperature is None else DEFAULT_FEATURE_SET
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}. Expected one of {list(FEATURE_SETS)}.")
    columns = FEATURE_SETS[feature_set]
    local = hours.tz_localize(None)
    dates = local.normalize()
    monday = dates - pd.to_timedelta(local.day_of_week, unit="D")
    cutoff = monday - pd.Timedelta(hours=24 - ISSUE_HOUR)
    phase = 2 * np.pi * (local.day_of_year - 1) / 365.25
    frame = pd.DataFrame({
        "hour": local.hour, "weekday": local.day_of_week, "weekend": local.day_of_week >= 5,
        "year_sin": np.sin(phase), "year_cos": np.cos(phase),
        **_lags(demand, local, cutoff, "lag_"),
    }, index=hours)
    if feature_set == "base":
        return frame
    if temperature is None:
        raise ValueError(f"Hourly feature set {feature_set!r} requires historical temperature readings.")
    days = dates.unique()
    weather = temperature_features(temperature, days, include_trend="temp_change_24h" in columns)
    if "holiday" in columns:
        weather = weather.join(holiday_features(days))
    frame = frame.join(weather.reindex(dates).set_axis(hours))
    if "temp_lag_1w" in columns:
        for name, values in _lags(temperature, local, cutoff, "temp_lag_").items():
            frame[name] = values
    return frame[columns]
