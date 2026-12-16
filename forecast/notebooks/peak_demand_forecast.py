# Generated from reports/weekly_demand.ipynb by build_report.py.
# Edit the notebook and rebuild to update this file.

# %% [markdown]
# # Forecasting Sydney’s weekly peak demand
#
# At 22:00 each Sunday, the models forecast electricity demand for the coming week, Monday to Sunday. We reconstructed those forecasts for 2024 using two years of hourly demand and temperature readings from Sydney. The weekly peak is the highest hourly demand on the grid after allowing for rooftop solar generation. We measured the size of the peak in megawatts (MW) and assessed its timing separately from the fit of the hourly curve.

# %%
from pathlib import Path
import sys
import warnings

import pandas as pd

location = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in (location, *location.parents) if (p / "hourly_forecast" / "forecasting.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hourly_forecast.algorithms import LABELS
from hourly_forecast.features import COLD_C, HOT_C, FEATURES
from hourly_forecast.forecasting import (
    DATA, PLAUSIBLE_MW, SPIKE_MW, RECENT_HOURS, MIN_RECENT_HOURS,
    issue_time, week_hours, prepare_hourly, daily_summary, forecast_week, metrics,
)
from hourly_forecast.peaks import (
    forecast_peaks, daily_features, CORRECTION_WEEKS, MIN_CORRECTION_WEEKS,
)
from hourly_forecast.evaluation import (
    METHODS, PEAK_MAE, HOURLY_MAE, TIME_MAE, evaluate, common_weeks, export_results,
)
from hourly_forecast.presentation import cards, note, paragraph, table, figure
from hourly_forecast import report_plots as plots

plots.configure_charts()
TARGET_MONDAY = "2024-12-30"  # Start of the example week, in local time
DETAIL_MODEL = "lightgbm"     # Alternatives are ridge, xgboost and forecast (HistGB)
CONVERT_KW = False            # Exclude July 2023 demand unless the readings are treated as kW
TOLERANCE_PCT = 5.0           # Scoring only. This does not affect fitting or ranking.
if DETAIL_MODEL not in LABELS or DETAIL_MODEL == "baseline":
    raise ValueError("DETAIL_MODEL must name an hourly regression model.")
model_label = METHODS[DETAIL_MODEL]

# %%
raw = pd.read_csv(DATA, parse_dates=["timestamp"])
missing_fields = raw[["timestamp", "demand_mw", "temp_c"]].isna().sum().sum()
duplicate_clocks = raw.timestamp.duplicated().sum()
hourly = prepare_hourly(raw, convert_kw=CONVERT_KW)
demand = hourly.actual_mw
expected = len(hourly)
gap_count = int(hourly.missing_row.sum())
scale_count = int(hourly.scale_error.sum())
repair_count = int(hourly.spike.sum())
negative = int(demand.lt(0).sum())

# %%
weeks, skipped = evaluate(hourly)
results = weeks.loc[common_weeks(weeks)]
n, candidates = len(results), len(weeks) + len(skipped)
scored_hours = sum(len(week_hours(monday)) for monday in results.index)
band = f"±{TOLERANCE_PCT:g}%"

# %%
scores = metrics(results, tolerance_pct=TOLERANCE_PCT).drop(index="daily_peak_raw").sort_values(PEAK_MAE)
cal = scores.loc["daily_peak"]
base = scores.loc["baseline"]
improvement = 1 - cal[PEAK_MAE] / base[PEAK_MAE]
hit_gain = cal["Hit rate (%)"] - base["Hit rate (%)"]
best_hour = scores[HOURLY_MAE].idxmin()
best_time = scores[TIME_MAE].idxmin()
peak_error = results.actual_mw - results.daily_peak_mw
baseline_error = results.actual_mw - results.baseline_mw
wins = (peak_error.abs() < baseline_error.abs()).sum()
worst = peak_error.idxmax()
worst_row = results.loc[worst]
high = results.nlargest(5, "actual_mw")
high_scores = metrics(high, tolerance_pct=TOLERANCE_PCT)
high_mae = high_scores[PEAK_MAE]
high_under = int(high_scores.at["daily_peak", "Under weeks"])
hourly_gain = 1 - scores.at[best_hour, HOURLY_MAE] / base[HOURLY_MAE]

# %%
paragraph(f"The file contains {len(raw):,} hourly records from January 2023 to December 2024. "
          f"After cleaning, {demand.count():,} hours had usable demand readings ({demand.count()/expected:.2%} coverage). "
          f"Of the {candidates} full weeks in 2024, {n} had complete observations and forecasts from every method. "
          f"That gave us {scored_hours:,} hours to score.")
paragraph("We fitted a ridge regression to daily peaks and adjusted the largest of the seven forecasts "
          "for recent bias. Four other models forecast every hour. The baseline repeated the latest reading for the same "
          "weekday and hour from the previous four weeks.")
note(f"<b>Daily ridge had the lowest average error for weekly peaks.</b> Its mean absolute error was "
     f"{improvement:.1%} below the baseline. For the hourly curve, {METHODS[best_hour]} had the smallest "
     f"mean absolute error at {scores.at[best_hour, HOURLY_MAE]:,.1f} MW, {hourly_gain:.1%} below the baseline.")
cards([
    ("Weekly peak MAE", f"{cal[PEAK_MAE]:,.1f} MW", f"Baseline {base[PEAK_MAE]:,.1f} MW"),
    (f"Peaks within {band}", f"{cal['Hit rate (%)']:.1f}%", f"{int(cal['Hit weeks'])} of {int(cal['Relative weeks'])} weeks"),
    ("Accuracy (100% − MAPE)", f"{cal['Peak accuracy (%)']:.2f}%", f"Peak MAPE of {cal['Peak MAPE (%)']:.2f}%"),
    ("Largest shortfall", f"{peak_error.max():,.1f} MW", f"{peak_error.max()/worst_row.actual_mw:.1%} of the observed peak"),
])
top_misses = "all five of the largest weekly peaks" if high_under == len(high) else f"{high_under} of the five largest weekly peaks"
paragraph(f"These figures are for the adjusted daily ridge model. It underestimated {top_misses}. "
          f"In those five weeks its mean absolute error reached {high_mae['daily_peak']:,.1f} MW, "
          f"against {high_mae['baseline']:,.1f} MW for the baseline.")

# %% [markdown]
# ## 01   Data coverage
#
# The source file, demand_raw.csv, records the start of each hour, net demand and air temperature. All dates and times in this report follow Sydney local time, including the change of clocks in April and October.

# %%
integrity = ("No fields were blank and no rows were duplicated." if missing_fields == raw.duplicated().sum() == 0
             else f"The file contains {missing_fields} blank fields and {raw.duplicated().sum()} duplicate rows.")
paragraph(f"The file spans {raw.timestamp.min():%d %b %Y} to {raw.timestamp.max():%d %b %Y}. {integrity} "
          f"Matching the records to the {expected:,} hours in that period revealed a {gap_count}-hour gap. "
          f"On {duplicate_clocks} dates the clock went back and 02:00 occurred twice. "
          "Both readings were kept in their original order.")

# %% [markdown]
# ### Readings excluded, replaced or retained
#
# Percentages refer to the full hourly calendar. Gaps remain blank because the highest load may have occurred during an outage.

# %%
scale_action = ("Divide by 1,000 on the assumption that the source used kW." if CONVERT_KW
                else "Exclude demand and retain temperature. The source unit is unconfirmed.")
checks = [
    ("Change of scale", scale_count, "July 2023", scale_action),
    ("Missing hours", gap_count, "10–11 Feb 2024", "Both series are missing. The weekly peak is unknown."),
    ("Isolated spikes", repair_count, "Individual hours",
     f"Replace readings more than {SPIKE_MW:,} MW above or below both neighbours with their average."),
    ("Negative demand", negative, "Below zero", "Keep the readings. The file gives no reason to treat them as faults."),
]
table(pd.DataFrame([[k, f"{v:,} ({v/expected:.2%})", when, act] for k, v, when, act in checks],
                   columns=["Finding", f"Hours (of {expected:,})", "Period or test", "Treatment"]), prose=True)
figure(plots.plot_cleaning(hourly))

# %%
audit = []
for label, values in [("Demand as supplied (mixed scale)", hourly.demand_mw), ("Clean net demand (MW)", demand),
                      ("Temperature (°C)", hourly.temp_c)]:
    audit.append([label, f"{values.count():,}", f"{values.count()/expected:.2%}",
                  *[f"{v:,.1f}" for v in [values.min(), values.median(), values.max()]]])
table(pd.DataFrame(audit, columns=["Series", "Hours recorded", "Coverage", "Minimum", "Median", "Maximum"]))
paragraph(f"The scale check flags readings above {PLAUSIBLE_MW:,} in absolute value, "
          "including a lone reading between two flagged hours when both neighbours are available. "
          "Section 5 compares the treatment of July 2023 under two assumptions about the units.")

# %% [markdown]
# ## 02   Demand and temperature
#
# ### Daily peaks across the two years
#
# The two daily maxima can occur at different hours. Each series requires a full day of observations, including 23 or 25 hours when the clocks change. The darker line follows the median of the last seven days. The dashed line marks the day of highest demand.

# %%
daily = daily_summary(hourly)
paired = daily.dropna(subset=["peak_mw", "temp_max_c"]).copy()
paired["season"] = "Spring and autumn"
paired.loc[paired.index.month.isin([6, 7, 8]), "season"] = "Winter"
paired.loc[paired.index.month.isin([12, 1, 2]), "season"] = "Summer"
figure(plots.plot_daily(daily))

seasons = ["Winter", "Summer", "Spring and autumn"]
seasonal = paired.groupby("season").peak_mw.agg(["size", "median", "max"]).loc[seasons]
shoulder = seasonal.at["Spring and autumn", "median"]
limit = 10_000
counts = paired.peak_mw.gt(limit).groupby(paired.season).sum()
table(pd.DataFrame({
    "Season": ["Winter (Jun–Aug)", "Summer (Dec–Feb)", "Spring and autumn"],
    "Days": seasonal["size"],
    "Median peak (MW)": seasonal["median"].map("{:,.1f}".format),
    "vs spring and autumn": [f"{v/shoulder - 1:+.1%}" if s != seasons[-1] else "Reference"
                              for s, v in seasonal["median"].items()],
    "Maximum (MW)": seasonal["max"].map("{:,.1f}".format),
    "Days above 10,000 MW": [f"{counts[s]} ({counts[s]/size:.1%})" for s, size in seasonal["size"].items()],
}))
winter_delta = seasonal.at["Winter", "median"] / shoulder - 1
summer_delta = seasonal.at["Summer", "median"] / shoulder - 1
winter_caveat = ("July 2023 is included on the assumption that the readings were in kW." if CONVERT_KW
                 else "July 2023 is absent from the winter sample because of the change in scale.")
paragraph(f"The typical winter day had a higher peak. Across {len(paired)} complete days, the winter median "
          f"was {winter_delta:.1%} above spring and autumn. The summer median differed by just {abs(summer_delta):.1%}, "
          f"even though the highest reading in the two years came in summer. {winter_caveat}")

# %% [markdown]
# ### Hot days
#
# Each dot pairs the highest temperature and demand on one day. The line joins medians for 2 °C bands with at least five observations.

# %%
figure(plots.plot_temperature_response(paired))
hot = paired.loc[paired.temp_max_c.ge(30)]
hot_high = hot.peak_mw.gt(limit).sum()
paragraph(f"Only {len(hot)} days reached 30 °C ({len(hot)/len(paired):.1%} of the sample). "
          f"Demand exceeded 10,000 MW on {hot_high} of them ({hot_high/len(hot):.1%}). "
          "The small number of very hot days limits what the sample tells us about demand at those temperatures.")

# %% [markdown]
# ### When demand peaks during the day
#
# The profiles average all valid readings at each local hour. Public holidays stay in their calendar group.

# %%
figure(plots.plot_hourly_profile(demand))
profile = demand.groupby([demand.index.hour, demand.index.day_of_week >= 5]).mean().unstack()
weekday, weekend = profile[False], profile[True]
hour = weekday.idxmax()
paragraph(f"From Monday to Friday, demand was lowest at {weekday.idxmin():02d}:00 and highest at {hour:02d}:00 "
          f"on average. At {hour:02d}:00 it averaged {weekday.at[hour]:,.0f} MW on weekdays "
          f"and {weekend.at[hour]:,.0f} MW on weekends, a difference of {1 - weekend.at[hour]/weekday.at[hour]:.1%}.")

# %% [markdown]
# ## 03   Forecast methods
#
# The forecast covers the seven days from Monday to Sunday. At the 22:00 Sunday cut-off, the last completed hour started at 21:00. All weather variables come from historical observations. The models had no weather forecast for the coming week.
#
# ### Inputs at the time of issue

# %%
cutoff = issue_time(TARGET_MONDAY)
hours = week_hours(TARGET_MONDAY)
history = demand.loc[demand.index < cutoff]
past_temperature = hourly.loc[hourly.index < cutoff, "temp_c"]

def mw(v):
    return f"{v:,.1f}" if pd.notna(v) else "—"

# %%
daily_x = daily_features(hourly.loc[hourly.index < cutoff], hours[-1].date())
features = [
    ("Calendar", "Hour, weekday, weekend flag, annual cycle and public holiday flags.",
     "Day of the week, annual cycle and public holiday flags."),
    ("Demand", "The same hour on the same weekday one to four weeks earlier.",
     "Daily peaks on the same weekday over the past four weeks and their mean. Mean and maximum "
     "demand over seven days and mean demand over 28 days."),
    ("Temperature", "The four temperature summaries used by daily ridge, plus readings for the same "
     "hour and weekday one to four weeks earlier.",
     "The maximum on the same weekday last week and the maximum, minimum and mean over the last 48 hours."),
    ("Heat and cold", "Heating and cooling terms for the four summaries and the change in mean temperature "
     "between the two most recent 24-hour periods.",
     "Heating and cooling terms for each of the four temperature summaries."),
]
table(pd.DataFrame(features, columns=["Input", f"Hourly models ({len(FEATURES)} features)",
                                     f"Daily ridge ({daily_x.shape[1]} features)"]), prose=True)
paragraph(f"Cooling terms measure degrees above {HOT_C} °C. Heating terms measure degrees below {COLD_C} °C. "
          "Each is zero on the other side of its threshold. Holiday flags use the regular New South Wales "
          "calendar for the forecast date and the same weekday a week earlier.")

# %% [markdown]
# ### How the models produce a weekly peak
#
# Hourly ridge, histogram gradient boosting (HistGB), XGBoost and LightGBM use the same inputs. Each produces a forecast for every hour of the week. The highest value gives the weekly peak. In a tie, the first occurrence sets the time.
#
# The daily ridge regression predicts seven daily maxima. The highest of the seven gives the initial weekly estimate. The model can identify a peak day but cannot distinguish hours within that day.
#
# The same-hour baseline takes last week’s reading for each weekday and hour. If it is unavailable, the baseline looks back two, three and then four weeks. The forecast stays blank if none is available.

# %%
paragraph(f"<b>Weekly bias adjustment.</b> The daily model adds the mean signed error "
          f"(actual peak less forecast) from up to {CORRECTION_WEEKS} completed, scored weeks. "
          f"The week still in progress at 22:00 on Sunday is excluded. With fewer than {MIN_CORRECTION_WEEKS} "
          "eligible weeks, only the unadjusted estimate is available.")

# %% [markdown]
# ## 04   Backtest design
#
# The first forecast week began on 1 January 2024 and the last on 23 December. Each Sunday the models were refitted on the history available at the time. All seven days were forecast together. Each comparison uses the same weeks, with a complete record of actual demand and a full forecast from every method.

# %%
degraded = results.loc[results.recent_missing_hours.gt(0)]
skip_info = ", ".join(f"{d:%d %b} ({int(row.missing_hours)} missing hours in "
                      f"{'the target week' if row.reason == 'target' else 'recent history'})"
                      for d, row in skipped.iterrows())
gap_info = " and ".join(f"{int(v)} hours for the week of {d:%d %b}" for d, v in degraded.recent_missing_hours.items())
paragraph(f"<b>{n} of {candidates} weeks qualified ({n/candidates:.1%}).</b> The excluded week began on {skip_info}. "
          f"Recent demand records were missing {gap_info}. "
          f"Both met the minimum of {MIN_RECENT_HOURS} usable readings in the {RECENT_HOURS} hours before issue.")

# %%
paragraph("Mean absolute error (MAE) gives the average size of the miss in MW. Mean absolute percentage "
          "error (MAPE) divides each absolute miss by the observed peak before averaging across weeks. "
          f"Accuracy is 100% minus MAPE. The share within {band} counts weeks inside that band, including "
          "both boundaries. The band was chosen for this comparison.")

# %% [markdown]
# ## 05   Forecast performance

# %% [markdown]
# ### Weekly peak size
#
# The table ranks models by mean absolute error. The share below actual includes every underestimate, even those within the tolerance band.

# %%
rank = pd.DataFrame({
    "Method": [METHODS[k] for k in scores.index],
    "MAE (MW)": scores[PEAK_MAE].map(mw),
    "MAPE": scores["Peak MAPE (%)"].map("{:.2f}%".format),
    "Accuracy": scores["Peak accuracy (%)"].map("{:.2f}%".format),
    f"Within {band}": scores["Hit rate (%)"].map("{:.1f}%".format),
    "Below actual": scores["Under rate (%)"].map("{:.1f}%".format),
    "Largest shortfall (MW)": scores["Max underprediction (MW)"].map(mw),
})
table(rank, highlight=METHODS[scores.index[0]])
paragraph(f"Daily ridge was within {band} in {int(cal['Hit weeks'])} of {n} weeks, compared with "
          f"{int(base['Hit weeks'])} for the baseline. The difference was {abs(hit_gain):.1f} percentage points. "
          f"Daily ridge was closer to the observed peak in {wins} weeks ({wins/n:.1%}).")

# %% [markdown]
# ### Direction of the errors
#
# The length of each bar segment shows the share of weeks. Labels give the number of weeks.

# %%
figure(plots.plot_error_bands(scores))
paragraph(f"Daily ridge fell short by more than {TOLERANCE_PCT:g}% in {int(cal['Under beyond tolerance'])} "
          f"weeks and overshot by more than {TOLERANCE_PCT:g}% in {int(cal['Over beyond tolerance'])}. "
          f"The baseline fell short by more than {TOLERANCE_PCT:g}% in {int(base['Under beyond tolerance'])} weeks.")

# %% [markdown]
# ### Hourly demand and the time of the peak
#
# Hourly MAE is calculated within each week and then averaged with equal weight per week. Timing error is the absolute time between the predicted and observed peaks, including any difference in date. A correct date means both peaks fell on the same local calendar day.

# %%
timing = scores.dropna(subset=[HOURLY_MAE]).sort_values(HOURLY_MAE)
actual_days = results.actual_time.dt.tz_localize(None).dt.normalize()
day_matches = results.daily_peak_day.eq(actual_days).sum()
table(pd.DataFrame({
    "Hourly method": [METHODS[k] for k in timing.index],
    "Hourly MAE (MW)": timing[HOURLY_MAE].map("{:,.1f}".format),
    "Mean timing error (hours)": timing[TIME_MAE].map("{:.1f}".format),
    "Correct peak date": [f"{results[k + '_time'].dt.date.eq(results.actual_time.dt.date).mean():.1%}" for k in timing.index],
}), highlight=METHODS[best_hour])
paragraph(f"{METHODS[best_hour]} had the lowest error across all hours. {METHODS[best_time]} came closest "
          f"to the time of the peak, though it still missed by {scores.at[best_time, TIME_MAE]:.1f} hours "
          f"on average. Daily ridge identified the peak date in {day_matches} of {n} weeks ({day_matches/n:.1%}).")

# %% [markdown]
# ### The July 2023 unit discrepancy
#
# The source file does not establish the units of the July readings. Both runs below use the same scoring weeks. The first excludes the affected readings. The second assumes they were in kW and divides them by 1,000. The percentage change is relative to exclusion.

# %%
alternative = prepare_hourly(raw, convert_kw=not CONVERT_KW)
other_weeks, _ = evaluate(alternative)
shared = common_weeks(weeks, other_weeks)
scenarios = {CONVERT_KW: metrics(weeks.loc[shared]), not CONVERT_KW: metrics(other_weeks.loc[shared])}
excluded = scenarios[False].loc[scores.index, PEAK_MAE]
converted = scenarios[True].loc[scores.index, PEAK_MAE]
sensitivity = pd.DataFrame({
    "Method": [METHODS[k] for k in scores.index],
    "Excluded, MAE (MW)": excluded.map(mw),
    "Rescaled, MAE (MW)": converted.map(mw),
    "Change in peak MAE": (converted / excluded - 1).map(lambda x: f"{x:+.1%}" if x else "0.0%"),
})
table(sensitivity, highlight=METHODS["daily_peak"])
treatment = "rescales" if CONVERT_KW else "excludes"
paragraph(f"The main analysis {treatment} the affected readings. Across {len(shared)} comparable weeks, "
          f"daily ridge had a peak MAE of {excluded['daily_peak']:.1f} MW with July excluded and "
          f"{converted['daily_peak']:.1f} MW with July rescaled. The direction of the change differed by model. "
          "Forecast errors alone cannot establish the original unit.")

# %% [markdown]
# ## 06   The highest demand weeks
#
# The lower panel shows actual demand less the daily ridge forecast. Orange bars mark underestimates and blue bars mark overestimates. The grey band covers the week with missing demand readings.

# %%
figure(plots.plot_backtest(results))
normal = results[results.recent_missing_hours.eq(0)]
normal_scores = metrics(normal)
paragraph(f"For the {len(normal)} weeks with complete demand history over the preceding seven days, peak MAE "
          f"was {normal_scores.at['daily_peak', PEAK_MAE]:,.1f} MW for daily ridge and "
          f"{normal_scores.at['baseline', PEAK_MAE]:,.1f} MW for the baseline. This subset also excludes "
          "the highest peak of the year, so the difference cannot be attributed to missing data alone.")

# %% [markdown]
# ### Five largest observed peaks
#
# These weeks were selected after the event and ranked by observed demand. A positive error means the forecast was low. Percentages use the observed peak in each week.

# %%
def deviation(err):
    return [f"{e:+,.1f} ({e/a:+.1%})" for e, a in zip(err, high.actual_mw)]

table(pd.DataFrame({
    "Week of": high.index.strftime("%d %b %Y"),
    "Actual (MW)": high.actual_mw.map(mw),
    "Daily ridge (MW)": high.daily_peak_mw.map(mw),
    "Ridge error (MW, %)": deviation(high.actual_mw - high.daily_peak_mw),
    "Baseline error (MW, %)": deviation(high.actual_mw - high.baseline_mw),
}))
note(f"Daily ridge underestimated {top_misses}. "
     f"The shortfall exceeded {TOLERANCE_PCT:g}% in {int(high_scores.at['daily_peak', 'Under beyond tolerance'])} weeks. "
     f"Mean absolute error was {high_mae['daily_peak']:,.1f} MW for daily ridge and "
     f"{high_mae['baseline']:,.1f} MW for the baseline.", risk=True)

# %% [markdown]
# ### The largest shortfall

# %%
hot_day = daily.loc[worst_row.actual_time.normalize()]
paragraph(f"<b>{worst_row.actual_time:%d %B %Y, %H:%M}.</b> Demand reached {worst_row.actual_mw:,.1f} MW "
          f"against a daily ridge forecast of {worst_row.daily_peak_mw:,.1f} MW, a shortfall of "
          f"{peak_error.max():,.1f} MW. The temperature was {hot_day.peak_temp_c:.1f} °C at the peak "
          f"and reached {hot_day.temp_max_c:.1f} °C that day. At issue, {int(worst_row.recent_missing_hours)} "
          f"of the previous {RECENT_HOURS} hours were missing. This one event cannot separate the effect of "
          "the heat from that of the data gap.")
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Degraded forecast")
    replay = forecast_week(demand, worst, temperature=hourly.temp_c, compare=True)
figure(plots.plot_forecast(replay, demand, method=DETAIL_MODEL))
next_monday = worst + pd.Timedelta(weeks=1)
if next_monday in results.index:
    after_peak = results.loc[next_monday]
    paragraph(f"The chart shows the separate {model_label} hourly forecast. In the week starting "
              f"{next_monday:%d %B}, the baseline repeated the previous peak of "
              f"{after_peak.baseline_mw:,.1f} MW. Actual demand peaked at {after_peak.actual_mw:,.1f} MW, "
              f"leaving the baseline {after_peak.baseline_mw - after_peak.actual_mw:,.1f} MW too high.")

# %% [markdown]
# ## 07   A single week in detail
#
# The weekly estimate comes from daily ridge. Its bias adjustment applies only to the weekly maximum. The hourly model supplies the expected time of the peak and a separate estimate of its size.

# %%
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Degraded forecast")
    prediction = forecast_week(history, TARGET_MONDAY, temperature=past_temperature, compare=True)
    day_forecasts, peak = forecast_peaks(hourly, TARGET_MONDAY)
observed = demand.reindex(prediction.index)
recent = history.reindex(pd.date_range(end=cutoff - pd.Timedelta(hours=1), periods=RECENT_HOURS, freq="h"))
hourly_detail = prediction[f"{DETAIL_MODEL}_mw"]
available = observed.count()
full = available == len(observed)
if pd.isna(peak.peak_mw):
    raise ValueError(f"Fewer than {MIN_CORRECTION_WEEKS} completed weeks are available for calibration.")
history_note = ("complete" if not recent.isna().any() else f"missing {recent.isna().sum()} hours")
coverage_note = ("The full hourly series is available for comparison." if full else
                 "The grey area has no observations. This example is excluded from the full-week scores.")
paragraph(f"<b>{prediction.index[0]:%d %B %Y} to {prediction.index[-1]:%d %B %Y}.</b> "
          f"The simulated forecast was issued at {cutoff:%H:%M on %d %B %Y}. Demand history over the "
          f"preceding {RECENT_HOURS} hours was {history_note}. We can check {available} of the "
          f"{len(observed)} forecast hours ({available / len(observed):.1%}). {coverage_note}")
cards([
    ("Estimated weekly peak", f"{peak.peak_mw:,.1f} MW", "Daily ridge after adjustment"),
    ("Peak of the hourly curve", f"{hourly_detail.max():,.1f} MW", model_label),
    ("Expected peak time", f"{hourly_detail.idxmax():%d %b, %H:%M}", f"{model_label} · Sydney time"),
])
figure(plots.plot_forecast(prediction, observed, method=DETAIL_MODEL))

# %%
hour_by_day = hourly_detail.groupby(hourly_detail.index.tz_localize(None).normalize())
comparison = pd.DataFrame({
    "Date": day_forecasts.index.strftime("%d %b"),
    "Day": day_forecasts.index.strftime("%a"),
    "Daily ridge (MW)": day_forecasts.map(mw),
    f"{model_label} maximum (MW)": hour_by_day.max().map(mw),
    f"{model_label} peak time": hour_by_day.idxmax().dt.strftime("%H:%M"),
})
table(comparison)

# %% [markdown]
# ## 08   Findings

# %%
actual = results.actual_mw
evening_count = int(results.actual_time.dt.hour.between(18, 23).sum())
paragraph(f"<b>Winter had the higher typical peak.</b> The median daily peak was "
          f"{seasonal.at['Winter', 'median']:,.1f} MW in winter, {winter_delta:.1%} above spring and autumn. "
          f"In summer the median was {seasonal.at['Summer', 'median']:,.1f} MW, a difference of only "
          f"{abs(summer_delta):.1%} from spring and autumn. The highest demand in the two years, "
          f"{paired.peak_mw.max():,.1f} MW, came on {paired.peak_mw.idxmax():%d %B %Y}.")
paragraph(f"<b>Weekly peaks ranged from {actual.min():,.1f} to {actual.max():,.1f} MW</b> "
          f"in the backtest, with a median of {actual.median():,.1f} MW. Adjusted daily ridge was closer "
          f"than the baseline in {wins} of {n} weeks ({wins/n:.1%}). Across the full sample it reduced "
          f"mean absolute error by {base[PEAK_MAE] - cal[PEAK_MAE]:,.1f} MW.")

remaining = results.drop(index=high.index)
remaining_scores = metrics(remaining, tolerance_pct=TOLERANCE_PCT)

def group_row(label, sample, measures):
    model = measures.loc["daily_peak"]
    return [label, mw(sample.actual_mw.mean()), mw(model[PEAK_MAE]),
            mw(measures.at["baseline", PEAK_MAE]), f"{model['Hit rate (%)']:.1f}%", int(model["Under weeks"])]

groups = [
    group_row(f"All {n} weeks", results, scores),
    group_row(f"Highest {len(high)} peaks", high, high_scores),
    group_row(f"Other {len(remaining)} weeks", remaining, remaining_scores),
]
table(pd.DataFrame(groups, columns=["Sample", "Mean peak (MW)", "Daily ridge MAE (MW)",
                                    "Baseline MAE (MW)", f"Ridge within {band}", "Ridge below actual (weeks)"]),
      highlight=f"All {n} weeks")
high_share = peak_error.loc[high.index].abs().sum() / peak_error.abs().sum()
paragraph(f"The five largest peaks accounted for {len(high)/n:.1%} of the weeks and "
          f"<b>{high_share:.1%} of the total absolute error</b> for daily ridge. Its largest miss "
          f"came in the week of {worst:%d %B %Y}, when it underestimated demand by {peak_error.max():,.1f} MW.")
paragraph(f"<b>Peak timing remained uncertain.</b> In {evening_count} of {n} weeks "
          f"({evening_count/n:.1%}), demand peaked in an hour starting between 18:00 and 23:00. "
          f"{METHODS[best_hour]} had the smallest hourly MAE ({scores.at[best_hour, HOURLY_MAE]:,.1f} MW), "
          f"yet its peak time was off by {scores.at[best_hour, TIME_MAE]:.1f} hours on average. "
          f"{METHODS[best_time]} had the lowest mean timing error at "
          f"{scores.at[best_time, TIME_MAE]:.1f} hours.")
paragraph(f"The seasonal comparison uses {len(paired)} complete days in 2023 and 2024. Model scores cover "
          f"{n} weeks between {results.index.min():%d %B %Y} and "
          f"{results.index.max() + pd.Timedelta(days=6):%d %B %Y}. Neither weather forecasts nor "
          "observations from the target week entered the models.")

# %%
export_results(ROOT / "outputs", TARGET_MONDAY, prediction, day_forecasts, peak, weeks, skipped)
