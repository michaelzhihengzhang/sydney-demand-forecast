"""Estimate seven daily peaks and calibrate only their weekly maximum."""

import numpy as np
import pandas as pd

from .algorithms.linear import ridge
from .features import COLD_C, HOT_C, ISSUE_HOUR, holiday_features, issue_time, temperature_features
from .forecasting import check_recent_hours, daily_summary


CORRECTION_WEEKS = 12
MIN_CORRECTION_WEEKS = 8
MIN_TRAINING_DAYS = 56


def _at_issue(demand, cutoff):
    """Summarise only load observations available when the target week is issued."""
    def recent(days):
        part = demand[(demand.index >= cutoff - pd.Timedelta(days=days)) & (demand.index < cutoff)]
        return part if part.count() >= 12 * days else part.iloc[:0]

    week = recent(7)
    return {"level_7d": week.mean(), "peak_7d": week.max(), "level_28d": recent(28).mean()}


def daily_features(hourly, end):
    """Return one row per local day up to ``end``, with only what is known when its week is forecast."""
    demand = hourly["actual_mw"]
    temperature = hourly["temp_c"]
    days = pd.date_range(demand.index[0].tz_localize(None).normalize(), end, freq="D")
    monday = days - pd.to_timedelta(days.day_of_week, unit="D")
    # Last week's Sunday is only known up to the issue hour.
    known = (demand.index.day_of_week != 6) | (demand.index.hour < ISSUE_HOUR)

    def daily_max(series):
        return series.groupby(series.index.tz_localize(None).normalize()).max()

    frame = pd.DataFrame(index=days)
    for weeks in range(1, 5):
        source = daily_max(demand[known] if weeks == 1 else demand)
        frame[f"peak_{weeks}w"] = source.reindex(days - pd.Timedelta(weeks=weeks)).to_numpy()
    frame["peak_4w_mean"] = frame[[f"peak_{weeks}w" for weeks in range(1, 5)]].mean(axis=1)
    weather = temperature_features(temperature, days)
    frame["temp_max_1w"] = weather.pop("temp_max_1w")
    for weekday in range(7):
        frame[f"weekday_{weekday}"] = (days.day_of_week == weekday).astype(float)
    phase = 2 * np.pi * (days.day_of_year - 1) / 365.25
    frame["year_sin"], frame["year_cos"] = np.sin(phase), np.cos(phase)
    frame = frame.join(holiday_features(days))
    issued = {start: _at_issue(demand, issue_time(start)) for start in monday.unique()}
    frame = frame.join(pd.DataFrame.from_dict(issued, orient="index").reindex(monday).set_axis(days))
    return frame.join(weather)


class _PeakHistory:
    """Uncorrected forecasts and their errors, refitted for each issue date and kept for reuse."""

    def __init__(self, hourly, end):
        self.features = daily_features(hourly, end)
        self.actual = daily_summary(hourly)["peak_mw"].tz_localize(None)
        self.complete = self.actual.dropna()
        self._forecasts = {}

    def daily(self, monday):
        """Fit on the complete days before the issue Sunday and predict the seven daily peaks."""
        if monday not in self._forecasts:
            train = self.complete[self.complete.index < monday - pd.Timedelta(days=1)]
            if len(train) < MIN_TRAINING_DAYS:
                raise ValueError(f"At least {MIN_TRAINING_DAYS} complete days of training data are required.")
            days = pd.date_range(monday, periods=7, freq="D")
            model = ridge().fit(self.features.loc[train.index], train)
            self._forecasts[monday] = pd.Series(model.predict(self.features.loc[days]), index=days)
        return self._forecasts[monday]

    def _error(self, monday):
        actual = self.actual.reindex(pd.date_range(monday, periods=7, freq="D"))
        if actual.isna().any() or pd.isna(self.features.at[monday, "level_7d"]):
            return None
        return actual.max() - self.daily(monday).max()

    def correction(self, monday):
        """Average the latest errors. The week still running at issue time is never used."""
        errors = []
        week = monday - pd.Timedelta(weeks=2)
        if len(self.complete) < MIN_TRAINING_DAYS:
            return np.nan, 0
        # A span of 56 calendar days may contain fewer than 56 valid training targets.
        last_required_day = self.complete.index[MIN_TRAINING_DAYS - 1]
        while len(errors) < CORRECTION_WEEKS and last_required_day < week - pd.Timedelta(days=1):
            error = self._error(week)
            if error is not None:
                errors.append(error)
            week -= pd.Timedelta(weeks=1)
        return (float(np.mean(errors)) if len(errors) >= MIN_CORRECTION_WEEKS else np.nan), len(errors)

    def week(self, monday):
        raw = self.daily(monday).max()
        correction, weeks = self.correction(monday)
        return {"raw_mw": raw, "correction_mw": correction, "peak_mw": raw + correction,
                "correction_weeks": weeks}


def forecast_peaks(hourly, monday):
    """Return the seven daily peaks and a summary of the weekly peak.

    The correction applies to the weekly peak only. ``peak_mw`` is missing when fewer than eight earlier weeks
    can be scored, and ``raw_mw`` is then the only estimate.
    """
    check_recent_hours(hourly["actual_mw"], monday)
    monday = pd.Timestamp(monday)
    history = _PeakHistory(hourly.loc[hourly.index < issue_time(monday)], monday + pd.Timedelta(days=6))
    return history.daily(monday).rename("peak_mw"), pd.Series(history.week(monday))


def backtest_peaks(hourly, mondays):
    """Use the same issue eligibility as the hourly backtest. Keep the peak day for diagnostics."""
    mondays = pd.DatetimeIndex(mondays)
    if mondays.empty or mondays.tz is not None or not mondays.is_unique or not (
            (mondays.day_of_week == 0).all() and mondays.equals(mondays.normalize())):
        raise ValueError("Expected distinct local Monday dates.")
    history = _PeakHistory(hourly, mondays.max() + pd.Timedelta(days=6))
    rows = []
    for monday in mondays:
        if pd.isna(history.features.at[monday, "level_7d"]):
            continue
        week = history.week(monday)
        rows.append({"monday": monday, "daily_peak_mw": week["peak_mw"], "daily_peak_raw_mw": week["raw_mw"],
                     "daily_peak_day": history.daily(monday).idxmax(), "correction_weeks": week["correction_weeks"]})
    columns = ["monday", "daily_peak_mw", "daily_peak_raw_mw", "daily_peak_day", "correction_weeks"]
    return pd.DataFrame(rows, columns=columns).set_index("monday").reindex(mondays.rename("monday"))
