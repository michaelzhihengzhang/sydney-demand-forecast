# Forecasting Sydney’s weekly peak demand

[Read the executed notebook](reports/weekly_demand.ipynb) · [Download the offline report](reports/weekly_demand.html) · [Inspect weekly results](outputs/weekly_backtest_2024.csv)

The forecast is issued at 22:00 on Sunday, Sydney time. It covers the following Monday to Sunday. The target is the highest **hourly net demand** in that week, in MW. The analysis also measures how well each hourly model predicts the shape of the week and the time of the peak.

The backtest covers 51 complete weeks in 2024, or 8,568 hours. A 48-hour gap on 10–11 February rules out the week starting 5 February. Forecasts in the next two weeks still have enough history to score.

| Measure | Adjusted daily ridge | Same-hour baseline |
| --- | ---: | ---: |
| Mean absolute error in the weekly peak | 357.6 MW | 481.1 MW |
| Mean absolute percentage error | 3.83% | 5.22% |
| Weeks within ±5% | 35 of 51 | 30 of 51 |
| Mean absolute error in the five highest weeks | 1,038.7 MW | 964.8 MW |

Daily ridge was closer to the observed peak in 32 of 51 weeks. It underestimated all five of the largest peaks. The largest miss came on 12 February, when demand reached 11,989.2 MW against an estimate of 8,670.7 MW.

LightGBM recorded the lowest hourly MAE at 561.2 MW. Hourly ridge came closest to the time of the peak, with a mean timing error of 39.0 hours. These are different tasks. A model can fit the hourly curve well and still put the highest point on the wrong day.

## Reading the report

The [HTML file](reports/weekly_demand.html) contains all figures and tables. Download it and open it locally to read or print the report. The [notebook](reports/weekly_demand.ipynb) contains the same analysis, with saved outputs and collapsible code cells.

Sections 1 and 2 cover data quality, temperature and demand. Sections 3 and 4 describe the inputs, forecast cut-off and scoring. Section 5 compares the models and checks how the July 2023 readings affect the estimates. Sections 6 to 8 examine the largest peaks, show a week crossing the year boundary and summarise the findings.

## Reproducing the analysis

The project uses Python 3.11. Run these commands in PowerShell from the project root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B build_report.py
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B -m unittest discover -s forecast/tests -v
```

With an existing environment, start at the build command. The build runs the notebook in a fresh kernel and writes the executed notebook, HTML, Python companion and three forecast CSVs. The Python companion uses `# %%` cells for interactive editors. Edit the notebook as the source of both copies. To regenerate only the HTML from saved outputs, run `python build_report.py --html-only`.

### Notebook settings

| Setting | Default | Effect |
| --- | --- | --- |
| `TARGET_MONDAY` | `2024-12-30` | Start of the example week. Only the first 48 hours of this week have observations. It falls outside the fixed backtest. |
| `DETAIL_MODEL` | `lightgbm` | Hourly curve used in the two detailed plots. The other choices are `ridge`, `xgboost` and `forecast` (HistGB). |
| `CONVERT_KW` | `False` | Excludes the July 2023 scale anomaly. Setting it to `True` assumes kW and converts to MW. The source unit remains unconfirmed. |
| `TOLERANCE_PCT` | `5.0` | Sets the inclusive error band for weekly peaks. It affects scoring only. |

### Running a single forecast

```python
import pandas as pd
from hourly_forecast.forecasting import DATA, forecast_week, prepare_hourly
from hourly_forecast.peaks import forecast_peaks

hourly = prepare_hourly(pd.read_csv(DATA))
monday = "2024-12-30"
curves = forecast_week(
    hourly.actual_mw, monday, temperature=hourly.temp_c, feature_set="full", compare=True
)
daily, weekly = forecast_peaks(hourly, monday)
print(weekly.peak_mw, curves.lightgbm_mw.idxmax())
```

## Model inputs

The four hourly regressions share 28 inputs. Daily ridge uses 31. Both use calendar terms, historical demand and temperature. The same-hour baseline repeats the latest available demand for the same weekday and hour in the previous four weeks.

Weather inputs include the previous week's same-day maximum and the maximum, minimum and mean in the 48 hours before issue. Each statistic has heating and cooling terms with fixed thresholds of 16 °C and 22 °C. The hourly models also use temperatures for the same hour one to four weeks earlier and the change in mean temperature between consecutive 24-hour windows.

The 48-hour summaries require at least 24 readings. The temperature change requires 12 readings in each half. A repeated hour when daylight saving ends is averaged for lag matching only. Each row uses information available at its own Sunday cut-off. There is no forecast-week weather input.

## Files

| Path | Contents |
| --- | --- |
| `data/demand_raw.csv` | Original demand and temperature readings, January 2023 to December 2024. The build reads this file without changing it. |
| `hourly_forecast/features.py` | Sydney issue times, lags, public holidays and historical weather. |
| `hourly_forecast/forecasting.py` | Data checks, cleaning, hourly forecasts, rolling backtest and scores. |
| `hourly_forecast/algorithms/` | Same-hour baseline, ridge, HistGB, XGBoost and LightGBM. |
| `hourly_forecast/peaks.py` | Daily features, daily ridge and the bias adjustment from completed weeks. |
| `hourly_forecast/evaluation.py` | Common scoring weeks and CSV exports. |
| `hourly_forecast/report_plots.py` and `presentation.py` | Charts, tables and report formatting. |
| `forecast/notebooks/peak_demand_forecast.py` | Python copy of the report, regenerated by the build. |
| `tests/` and `forecast/tests/` | Forecasting checks and tests of the published results. |

## Checking the numbers

- `outputs/weekly_backtest_2024.csv` lists all 52 candidate weeks. Filter `status` to `scored` and `scored_with_gaps` for the report. Compare `actual_mw` with `daily_peak_mw` or `baseline_mw`. Timestamps include the Sydney UTC offset.
- `outputs/hourly_comparison_YYYY-MM-DD.csv` gives one row per forecast hour for the four hourly models and the baseline.
- `outputs/peak_forecast_YYYY-MM-DD.csv` contains seven daily peaks, their maximum (`week_uncorrected`) and the adjusted weekly peak (`week`).
- `outputs/hourly_feature_ablation_2024.csv` is a separate research record. The report build neither reads nor updates it.

A positive error means the forecast was low. MAE averages absolute errors. MAPE averages absolute errors divided by actual demand, excluding zero or missing observations. The report gives **accuracy** as 100% minus MAPE. The **share within tolerance** counts how often the error actually fell inside the stated band. Each week carries equal weight. Percentages use unrounded figures.

A week with gaps in the preceding 168 hours qualifies if at least 84 hourly demand readings remain. The other status values are `skipped_target` for an incomplete target week, `skipped_history` for insufficient history and `partial_methods` for an incomplete set of forecasts. The five highest weeks are selected after scoring. Their share of total error uses the sum of absolute errors for adjusted daily ridge.

## Data rights

Copyright ENEA Australia Pty Ltd. All rights reserved. The supplied material is proprietary and confidential. The source data, reports and outputs are for authorised use only. Local development environments, caches and historical backup archives are excluded from version control.
