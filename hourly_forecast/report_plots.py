"""Figures for the Sydney demand notebook. All time axes use Sydney local time."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import ticker
from matplotlib.colors import LinearSegmentedColormap

from .algorithms import LABELS, PEAK_LABELS
from .features import FEATURE_SETS
from .forecasting import ZONE


INK = "#20354B"
BLUE = "#12629A"
TEAL = "#007F78"
ORANGE = "#C14C24"
GREY = "#77899D"
SEASONS = {"Summer": ORANGE, "Winter": BLUE, "Spring and autumn": GREY}
ALL_LABELS = LABELS | PEAK_LABELS


def configure_charts():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10, "axes.unicode_minus": False, "axes.titleweight": "bold",
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "figure.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 135,
    })


def _panel(ax, title, unit="MW"):
    ax.set_title(title, loc="left", pad=12, fontsize=13)
    ax.set_ylabel(unit, labelpad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE8EE", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#BDC9D2")
    ax.tick_params(length=0, pad=6)
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.margins(x=0.01, y=0.12)


def _dates(ax, index):
    days = (index[-1] - index[0]).days
    if days > 180:
        if days > 400:
            ax.set_xlim(index[0], index[-1])
        months = [1, 4, 7, 10] if days > 400 else range(1, 13)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=months, tz=ZONE))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y" if days > 400 else "%b", tz=ZONE))
    else:
        ax.set_xticks(index.normalize().unique())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=ZONE))


def plot_cleaning(hourly):
    """Keep separate vertical scales so the anomalous month cannot hide ordinary variation."""
    fig, (before, after) = plt.subplots(2, 1, sharex=True, figsize=(11, 5.8), layout="constrained")
    _panel(before, "Raw readings   |   Units unconfirmed for July 2023", "Reading (millions)")
    _panel(after, "Hourly net demand after cleaning")
    before.plot(hourly.index, hourly.demand_mw / 1e6, color=BLUE, lw=0.9)
    before.plot(hourly.demand_mw.where(hourly.scale_error) / 1e6, color=ORANGE, lw=0.7)
    before.set_ylim(bottom=-0.6)
    after.plot(hourly.index, hourly.actual_mw, color=TEAL, lw=0.45, alpha=0.8)
    after.axhline(0, color=INK, lw=0.8, alpha=0.55)
    negative = hourly.actual_mw[hourly.actual_mw < 0]
    after.scatter(negative.index, negative, color=ORANGE, s=9, zorder=3, label="Negative readings retained")
    spikes = hourly.actual_mw[hourly.spike]
    after.scatter(spikes.index, spikes, color=INK, marker="D", edgecolor="white", s=38, lw=0.8,
                  zorder=4, label="Isolated spikes replaced")
    converted = hourly.actual_mw[hourly.scale_error].notna().any()
    for mask, label in [(hourly.scale_error, "Rescaled" if converted else "Excluded"), (hourly.missing_row, "Missing")]:
        runs = mask.ne(mask.shift()).cumsum()
        for _, block in hourly[mask].groupby(runs[mask]):
            start = block.index[0]
            end = block.index[-1] + pd.Timedelta(hours=1)
            after.axvspan(start, end, color=ORANGE, alpha=0.12)
            after.annotate(f"{label} {len(block)} hours", xy=(start, 0.99),
                           xycoords=("data", "axes fraction"), color=ORANGE, va="top",
                           bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2))
    after.margins(y=0.19)
    after.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    _dates(after, hourly.index)
    return fig


def plot_daily(daily):
    """Show aligned daily maxima. A missing day also interrupts the seven-day median."""
    fig, (load, weather) = plt.subplots(2, 1, sharex=True, figsize=(11, 6), layout="constrained")
    for ax, series, title, unit, colour in [
        (load, daily.peak_mw, "Daily peak demand", "MW", BLUE),
        (weather, daily.temp_max_c, "Daily maximum temperature", "°C", ORANGE),
    ]:
        _panel(ax, title, unit)
        ax.plot(series.index, series, color=colour, lw=0.9, alpha=0.45, label="Daily reading")
        ax.plot(series.index, series.rolling(7).median(), color=colour, lw=1.8, label="Trailing 7-day median")
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.015), frameon=False, ncol=2, borderaxespad=0)
    high = daily.peak_mw.idxmax()
    for ax in (load, weather):
        ax.axvline(high, color=INK, lw=0.85, ls="--", alpha=0.6)
    load.scatter([high], [daily.peak_mw[high]], s=30, color=INK, zorder=4)
    load.annotate(f"{high:%Y-%m-%d}    {daily.peak_mw[high]:,.0f} MW",
                  (high, daily.peak_mw[high]), xytext=(9, -4), textcoords="offset points", fontsize=9)
    _dates(weather, daily.index)
    return fig


def plot_temperature_response(paired):
    fig, ax = plt.subplots(figsize=(11, 4.9), layout="constrained")
    _panel(ax, "Daily peaks and maximum temperatures", "Daily peak (MW)")
    for season in ("Spring and autumn", "Winter", "Summer"):
        part = paired[paired.season == season]
        ax.scatter(part.temp_max_c, part.peak_mw, label=f"{season} ({len(part)} days)",
                   color=SEASONS[season], s=20, alpha=0.52, edgecolors="none")
    # Use the observed median temperature as each bin's x coordinate.
    bins = np.floor(paired.temp_max_c / 2)
    medians = paired.groupby(bins).agg(temp=("temp_max_c", "median"), peak=("peak_mw", "median"),
                                      days=("peak_mw", "size"))
    medians.loc[medians.days < 5, "peak"] = np.nan
    ax.plot(medians.temp, medians.peak, color=INK, marker="o", ms=4, lw=2,
            label="Median by 2 °C band (5+ days)")
    ax.set_xlabel("Daily maximum temperature (°C)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False,
              fontsize=9, columnspacing=1.2, handlelength=1.8)
    return fig


def plot_hourly_profile(demand):
    fig, ax = plt.subplots(figsize=(11, 3.5), layout="constrained")
    _panel(ax, "Mean net demand by hour of day")
    for weekend, name, colour in [(False, "Monday to Friday", BLUE), (True, "Saturday and Sunday", TEAL)]:
        part = demand[(demand.index.day_of_week >= 5) == weekend]
        profile = part.groupby(part.index.hour).mean()
        ax.plot(profile.index, profile, lw=2, label=name, color=colour, marker="o", ms=4)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day in Sydney")
    ax.legend(frameon=False, loc="lower left")
    return fig


def plot_forecast(prediction, actual=None, *, method="forecast"):
    fig, ax = plt.subplots(figsize=(11, 4.1), layout="constrained")
    _panel(ax, f"Hourly net demand   |   {prediction.index[0]:%d %b %Y} to {prediction.index[-1]:%d %b %Y}")
    ax.plot(prediction.baseline_mw, color=GREY, lw=1.5, ls="--", label="Same-hour baseline")
    if actual is not None:
        measured = actual.reindex(prediction.index)
        missing = measured.isna()
        if missing.any():
            spans = missing.ne(missing.shift()).cumsum()
            for _, segment in measured[missing].groupby(spans[missing]):
                ax.axvspan(segment.index[0], segment.index[-1] + pd.Timedelta(hours=1), color="#EFF3F7")
        ax.plot(measured, color=INK, lw=1.6, label=f"Actual ({measured.count()} hours)" if missing.any() else "Actual")
    values = prediction[f"{method}_mw"]
    ax.plot(values, color=TEAL, lw=1.9, label=LABELS[method])
    peak = values.max()
    ax.scatter(values.idxmax(), peak, color=ORANGE, s=50, zorder=5,
               label=f"{LABELS[method]} peak of {peak:,.0f} MW")
    ax.set_xlim(prediction.index[0], prediction.index[-1] + pd.Timedelta(hours=1))
    _dates(ax, prediction.index)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, frameon=False,
              columnspacing=1.4, fontsize=9.5)
    return fig


def plot_feature_ablation(ablation):
    """Compare each addition with the immediately preceding feature set on the same weeks."""
    additions = {
        "levels": "Recent temperatures",
        "weather": "Heating and cooling terms",
        "lags": "Same-hour temperatures",
        "trend": "Change in mean temperature",
        "full": "Public holidays",
    }
    models = ["ridge", "forecast", "xgboost", "lightgbm"]
    columns = ["histgb" if k == "forecast" else k for k in models]
    labels = [f"{len(FEATURE_SETS[k])} inputs    + {name}" for k, name in additions.items()]
    cmap = LinearSegmentedColormap.from_list("gain", ["#F0AE85", "#F4F7FA", "#60C7BD"])
    fields = ["hourly_gain_vs_previous_pct", "peak_gain_vs_previous_pct"]
    bound = max(1, ablation[fields].abs().max().max())
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 3.7), layout="constrained")
    for ax, field, title in zip(axes, fields, ["Reduction in hourly MAE", "Reduction in peak MAE"]):
        values = ablation.pivot(index="feature_set", columns="model", values=field).loc[list(additions), columns]
        ax.imshow(values, cmap=cmap, vmin=-bound, vmax=bound, aspect="auto")
        ax.set_title(title, loc="left", pad=14, fontsize=12)
        ax.set_xticks(range(len(models)), [LABELS[k] for k in models], fontsize=9)
        ax.set_yticks(range(len(additions)), labels if ax is axes[0] else [])
        ax.tick_params(top=False, labeltop=True, bottom=False, labelbottom=False, length=0, pad=8)
        ax.spines[:].set_visible(False)
        for (row, col), value in np.ndenumerate(values.to_numpy()):
            label = f"{value:+.2f}%" if abs(value) >= 0.005 else "0.00%"
            ax.text(col, row, label, ha="center", va="center", color=INK, fontsize=10)
    return fig


def plot_error_bands(scores):
    """Show the three mutually exclusive outcomes in the same order as the score table."""
    tolerance = scores["Tolerance (%)"].iloc[0]
    fig, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    y = np.arange(len(scores))
    left = np.zeros(len(scores))
    for column, label, colour in [
        ("Under beyond tolerance", f"Under by more than {tolerance:g}%", ORANGE),
        ("Hit weeks", f"Within ±{tolerance:g}%", TEAL),
        ("Over beyond tolerance", f"Over by more than {tolerance:g}%", BLUE),
    ]:
        counts = scores[column]
        width = 100 * counts.to_numpy() / scores["Relative weeks"].to_numpy()
        bars = ax.barh(y, width, left=left, height=0.64, color=colour, label=label)
        ax.bar_label(bars, labels=[str(int(v)) if v else "" for v in counts],
                     label_type="center", color="white", fontsize=9, fontweight="bold")
        left += width
    ax.set_title("Weekly peak errors", loc="left", pad=14, fontsize=12)
    ax.set_yticks(y, [ALL_LABELS[k] for k in scores.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(ticker.PercentFormatter(100, decimals=0))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.015), borderaxespad=0,
              columnspacing=1.2, handlelength=1.5, fontsize=9)
    return fig


def plot_backtest(results):
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, height_ratios=[2, 1],
                                     figsize=(11, 5.8), layout="constrained")
    _panel(top, "Weekly peak demand")
    _panel(bottom, "Actual peak less adjusted daily ridge forecast (MW)")
    weekly = results.asfreq("W-MON")
    dates = weekly.index.tz_localize(ZONE)
    for key, label, colour in [("baseline_mw", "Same-hour baseline", GREY), ("actual_mw", "Actual", INK),
                               ("daily_peak_mw", ALL_LABELS["daily_peak"], TEAL)]:
        top.plot(dates, weekly[key], color=colour, lw=1.6, marker="o", ms=3, label=label,
                 ls="--" if key == "baseline_mw" else "-")
    top.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1.015), borderaxespad=0)
    error = weekly.actual_mw - weekly.daily_peak_mw
    bottom.bar(dates, error, width=4.8, color=np.where(error > 0, ORANGE, BLUE))
    bottom.axhline(0, color=INK, lw=0.8)
    for date in dates[weekly.actual_mw.isna()]:
        for ax in (top, bottom):
            ax.axvspan(date - pd.Timedelta(days=3.5), date + pd.Timedelta(days=3.5), color="#E3EAF0")
    if error.max() > 0:
        point = error.idxmax().tz_localize(ZONE)
        bottom.annotate(f"{point:%d %b}    Under by {error.max():,.0f} MW", (point, error.max()),
                        xytext=(12, -4), textcoords="offset points", color=ORANGE)
    _dates(bottom, dates)
    bottom.set_xlabel("Week starting Monday")
    return fig
