"""Regression checks for the project data and for release-time information limits."""

import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd

from hourly_forecast.algorithms import LABELS, seasonal_naive
from hourly_forecast.evaluation import METHODS, common_weeks, feature_ablation
from hourly_forecast.features import DEGREES, FEATURE_SETS, TEMPERATURES
from hourly_forecast.forecasting import (
    DATA, backtest, build_features, check_recent_hours, daily_summary,
    forecast_week, issue_time, metrics, prepare_hourly, week_hours,
)
from hourly_forecast.peaks import backtest_peaks, daily_features, forecast_peaks


class ForecastChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(DATA, parse_dates=["timestamp"])
        cls.hourly = prepare_hourly(cls.raw)
        cls.demand = cls.hourly.actual_mw

    def test_cleaning_and_real_extreme(self):
        h = self.hourly
        self.assertEqual(len(h), 17544)
        self.assertEqual((h.scale_error.sum(), h.missing_row.sum(), h.spike.sum()), (744, 48, 5))
        self.assertEqual((h.actual_mw.count(), h.actual_mw.lt(0).sum()), (16752, 43))
        self.assertEqual(h.actual_mw.max(), 11989.2)
        self.assertEqual(h.actual_mw.idxmax().strftime("%Y-%m-%d %H:%M"), "2024-02-12 19:00")
        self.assertEqual(len(daily_summary(h).dropna(subset=["peak_mw", "temp_max_c"])), 698)
        alternative = prepare_hourly(self.raw, convert_kw=True)
        self.assertEqual(alternative.actual_mw.count() - h.actual_mw.count(), 744)
        self.assertTrue(alternative.actual_mw[h.missing_row].isna().all())

    def test_no_lookahead_in_repairs(self):
        # A jump or a surrounded value at a boundary must stay identical after adding later data.
        for boundary in ("2024-01-07 22:00", "2024-01-08 00:00"):
            times = pd.date_range(end=pd.Timestamp(boundary) + pd.Timedelta(hours=1), periods=5, freq="h")
            for values in ([5000, 5000, 9500, 5000, 5000], [5000, 30000, 5000, 30000, 5000]):
                raw = pd.DataFrame({"timestamp": times, "demand_mw": values})
                for convert in (True, False):
                    past = prepare_hourly(raw.iloc[:3], convert_kw=convert)
                    full = prepare_hourly(raw, convert_kw=convert)
                    pd.testing.assert_frame_equal(past, full.iloc[:3])

    def test_daylight_saving_and_real_elapsed_windows(self):
        dates = daily_summary(self.hourly)
        self.assertEqual(len(week_hours("2024-04-01")), 169)
        self.assertEqual(len(week_hours("2024-09-30")), 167)
        self.assertEqual(dates.at[pd.Timestamp("2024-04-07", tz=dates.index.tz), "demand_hours"], 25)
        self.assertEqual(dates.at[pd.Timestamp("2024-10-06", tz=dates.index.tz), "demand_hours"], 23)
        features = daily_features(self.hourly, "2024-10-13")
        for monday in ("2024-04-08", "2024-10-07"):
            visible = self.hourly[self.hourly.index < issue_time(monday)]
            self.assertAlmostEqual(features.loc[monday, "level_7d"], visible.actual_mw.tail(168).mean())
            self.assertAlmostEqual(features.loc[monday, "temp_mean_2d"], visible.temp_c.tail(48).mean())

    def test_hourly_feature_cutoff_and_baseline_fallback(self):
        monday = "2024-06-24"
        horizon = week_hours(monday)
        actual = build_features(self.demand, horizon)
        history = self.demand.loc[self.demand.index < issue_time(monday)]
        pd.testing.assert_frame_equal(actual, build_features(history, horizon))
        self.assertTrue(actual.lag_1w.iloc[-2:].isna().all())
        self.assertEqual(seasonal_naive(actual).iloc[-1], actual.lag_2w.iloc[-1])

    def test_hourly_stages_reuse_daily_weather_and_keep_baseline(self):
        horizon = week_hours("2024-12-30")
        full = build_features(self.demand, horizon, temperature=self.hourly.temp_c)
        self.assertEqual([len(cols) for cols in FEATURE_SETS.values()], [9, 13, 21, 25, 26, 28])
        self.assertEqual(list(full), FEATURE_SETS["full"])
        for stage, fields in FEATURE_SETS.items():
            stage_x = build_features(self.demand, horizon, temperature=self.hourly.temp_c, feature_set=stage)
            pd.testing.assert_frame_equal(stage_x, full[fields])
        pd.testing.assert_series_equal(seasonal_naive(full), seasonal_naive(build_features(self.demand, horizon)))
        days = daily_features(self.hourly, "2025-01-05")
        shared = TEMPERATURES + DEGREES
        np.testing.assert_allclose(full[shared], days.loc[horizon.tz_localize(None).normalize(), shared])
        self.assertEqual(full.loc["2025-01-01"].holiday.sum(), 24)
        self.assertEqual(full.loc["2025-01-02"].holiday.sum(), 0)
        self.assertEqual(full.loc["2025-01-02"].holiday_1w.sum(), 24)
        self.assertTrue(full.temp_lag_1w.tail(2).isna().all())
        self.assertTrue(full.temp_lag_2w.tail(2).notna().all())
        self.assertAlmostEqual(full.temp_max_2d_hot.iloc[0], 0.9)
        self.assertAlmostEqual(full.temp_min_2d_cold.iloc[0], 1.8)
        with self.assertRaises(ValueError):
            build_features(self.demand, horizon, feature_set="full")

    def test_hourly_temperature_windows_and_wall_clock_lags(self):
        for monday in ("2024-04-08", "2024-10-07"):
            horizon = week_hours(monday)
            actual = build_features(self.demand, horizon, temperature=self.hourly.temp_c)
            before = self.hourly.loc[self.hourly.index < issue_time(monday)]
            temp = before.temp_c
            pd.testing.assert_frame_equal(actual, build_features(before.actual_mw, horizon, temperature=temp))
            self.assertAlmostEqual(actual.temp_mean_2d.iloc[0], temp.tail(48).mean())
            change = temp.tail(24).mean() - temp.iloc[-48:-24].mean()
            self.assertAlmostEqual(actual.temp_change_24h.iloc[0], change)
            # The preceding Sunday 02:00 either occurs twice or is skipped entirely.
            source = horizon[-22].tz_localize(None) - pd.Timedelta(weeks=1)
            same_clock = temp[temp.index.tz_localize(None) == source]
            self.assertEqual(len(same_clock), 2 if monday == "2024-04-08" else 0)
            np.testing.assert_allclose(actual.temp_lag_1w.iloc[-22], same_clock.mean())
        gap = build_features(self.demand, week_hours("2024-02-12"), temperature=self.hourly.temp_c)
        self.assertTrue(gap[["temp_max_2d", "temp_min_2d", "temp_mean_2d", "temp_change_24h"]].isna().all().all())

    def test_hourly_backtest_cannot_see_post_issue_temperatures(self):
        monday = "2024-06-24"
        cutoff = issue_time(monday)
        before = self.hourly.loc[self.hourly.index < cutoff]
        predictions = forecast_week(before.actual_mw, monday, temperature=before.temp_c, compare=True)
        changed = self.hourly.temp_c.copy()
        changed.loc[changed.index >= cutoff] = 99
        scored = backtest(self.demand, monday, monday, temperature=changed, compare=True).iloc[0]
        actual = self.demand.loc[predictions.index]
        for column, curve in predictions.items():
            method = column.removesuffix("_mw")
            self.assertAlmostEqual(curve.max(), scored[column])
            self.assertEqual(curve.idxmax(), scored[f"{method}_time"])
            self.assertAlmostEqual((actual - curve).abs().mean(), scored[f"{method}_hourly_mae"])

    def test_feature_ablation_pairs_weeks_and_uses_both_references(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="W-MON")

        def run(hourly, stage):
            ratio = {"base": 1, "levels": 0.9, "weather": 0.81}.get(stage, 0.8)
            sample = pd.DataFrame({"actual_mw": 100., "actual_time": dates}, index=dates)
            for key in METHODS:
                sample[key + "_mw"] = 100 - ratio * 10
                if key in LABELS:
                    sample[key + "_hourly_mae"] = [ratio * 100, ratio * 100, 999]
                    sample[key + "_time"] = dates
            # One failed method in one stage excludes that week from all comparisons.
            if stage == "trend":
                sample.loc[dates[-1], "ridge_mw"] = np.nan
            return sample, None

        with patch("hourly_forecast.evaluation._hourly_run", side_effect=run):
            scores = feature_ablation(self.hourly, run(self.hourly, "full")[0])
        self.assertEqual(len(scores), 24)
        self.assertTrue(scores.weeks.eq(2).all())
        weather = scores[scores.feature_set == "weather"]
        self.assertTrue(weather.hourly_wins_vs_base.eq(2).all())
        for target in ("hourly", "peak"):
            np.testing.assert_allclose(weather[f"{target}_gain_vs_base_pct"], 19)
            np.testing.assert_allclose(weather[f"{target}_gain_vs_previous_pct"], 10)

    def test_full_backtest_matches_truncated_release(self):
        monday = "2024-04-08"
        cutoff = issue_time(monday)
        truncated = prepare_hourly(self.raw[self.raw.timestamp < cutoff.tz_localize(None)])
        future_changed = self.hourly.copy()
        future_changed.loc[future_changed.index >= cutoff, ["actual_mw", "temp_c"]] = [16000, 55]
        days, released = forecast_peaks(truncated, monday)
        recalculated = backtest_peaks(future_changed, [monday]).iloc[0]
        self.assertEqual(recalculated.daily_peak_day, days.idxmax())
        self.assertEqual(recalculated.correction_weeks, 12)
        self.assertAlmostEqual(released.peak_mw, recalculated.daily_peak_mw)
        self.assertAlmostEqual(days.max(), recalculated.daily_peak_raw_mw)

    def test_gapped_warmup_uses_only_trainable_weeks(self):
        # July is excluded. Starting in June puts fewer valid days in the initial calendar window.
        with_gap = self.hourly.loc["2023-06-01":"2023-09-10"]
        _, forecast = forecast_peaks(with_gap, "2023-09-11")
        self.assertTrue(np.isfinite(forecast.raw_mw))
        self.assertLess(forecast.correction_weeks, 8)
        self.assertTrue(pd.isna(forecast.peak_mw))

    def test_week_eligibility_and_partial_history(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Degraded forecast")
            weeks, skipped = backtest(self.demand, "2024-02-05", "2024-02-19", return_skipped=True)
        self.assertEqual(skipped.loc["2024-02-05", "missing_hours"], 48)
        self.assertEqual(weeks.recent_missing_hours.tolist(), [46, 2])
        self.assertEqual(weeks.actual_mw.iloc[0], 11989.2)
        with self.assertRaises(ValueError):
            check_recent_hours(self.demand, "2025-01-06")

    def test_common_denominator_and_error_direction(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="W-MON")
        a = pd.DataFrame({key + "_mw": [90, 105, 99] for key in METHODS}, index=dates)
        a["actual_mw"] = 100
        a.loc[dates[2], "daily_peak_mw"] = np.nan
        b = a.copy()
        b.loc[dates[1], "baseline_mw"] = np.nan
        self.assertEqual(list(common_weeks(a, b)), [dates[0]])
        score = metrics(a.loc[common_weeks(a)]).loc["daily_peak"]
        self.assertEqual(score["Peak MAE (MW)"], 7.5)
        self.assertAlmostEqual(score["Peak MAPE (%)"], 7.5)
        self.assertEqual(score["Under rate (%)"], 50)
        self.assertEqual(score["Max underprediction (MW)"], 10)

    def test_accuracy_and_hit_rate_answer_different_questions(self):
        weeks = pd.DataFrame({
            "actual_mw": [100, 100, 100, 100, 0, 100, np.nan],
            "model_mw": [95, 105, 94, 107, 10, np.nan, 120],
        })
        score = metrics(weeks).loc["model"]
        self.assertEqual(score["Weeks"], 5)
        self.assertEqual(score["Relative weeks"], 4)
        self.assertAlmostEqual(score["Peak MAE (MW)"], 6.6)
        self.assertAlmostEqual(score["Peak MAPE (%)"], 5.75)
        self.assertAlmostEqual(score["Peak accuracy (%)"], 94.25)
        self.assertEqual(score["Hit weeks"], 2)
        self.assertEqual(score["Hit rate (%)"], 50)
        self.assertEqual(score["Under beyond tolerance"], 1)
        self.assertEqual(score["Over beyond tolerance"], 1)

        wider = metrics(weeks, tolerance_pct=6).loc["model"]
        self.assertEqual(wider["Hit rate (%)"], 75)
        self.assertEqual(wider["Peak accuracy (%)"], score["Peak accuracy (%)"])

    def test_percentage_metrics_exclude_undefined_values(self):
        weeks = pd.DataFrame({"actual_mw": [0, 50], "model_mw": [30, np.nan]})
        score = metrics(weeks).loc["model"]
        self.assertEqual(score["Relative weeks"], 0)
        self.assertTrue(pd.isna(score["Hit rate (%)"]))
        self.assertTrue(pd.isna(score["Peak accuracy (%)"]))
        for invalid in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                metrics(weeks, tolerance_pct=invalid)


if __name__ == "__main__":
    unittest.main()
