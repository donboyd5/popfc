"""Generator for notebooks/14_county_backtest.ipynb.

Run from project root (with venv active):
    python notebooks/_build_14_county_backtest.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOK_PATH = Path(__file__).parent / "14_county_backtest.ipynb"


def md(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip("\n"))


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip("\n"))


CELLS = [
    md("""
# 14 — County back-test: how well would this method have forecast the past?

**Why this notebook exists.** The county forecast (Notebooks 07-08) carries
forward the net migration it measures over a window of recent years.
Production measures it over 2020-2025, the only years in the Census
Bureau's current single-year-of-age file. For Washington County those five
years are the best five-year stretch since 2010. Is a five-year window the
right basis for a 25-year forecast?

**The test.** For every New York county and every launch year from 1995 to
2024, we forecast with only the history up to the launch year, then compare
the forecast with what the Census Bureau later published. We repeat that
with migration windows of 5, 10, 15, and 20 years.

**What it needs.** Population by sex and single year of age for every
county back to 1990. §1 builds that series from three published sources and
writes it to `data_interim/county_agesex_history.parquet`.

**How to read the errors.**

- *Error* is forecast minus published, as a percent of published. Positive
  means the forecast was too high.
- *Mean absolute error* is the typical size of the miss. *Mean error* is
  the bias: whether the misses lean one way.
- *Horizon* is years after the launch year.
- *Age error* is the percent of the population sitting in the wrong sex ×
  5-year age group: `sum(|forecast − published|) / 2 / total`.

**Two benchmarks give the errors scale.** "No change" holds the launch-year
population (and its age structure) fixed. "Straight line" extends the last
ten years' change in the total.

**What the back-test engine is.** `popfc.backtest` does the same arithmetic
as the production engine on arrays, so that all 62 counties, 30 launch
years, and 17 method variants run in a few seconds. `tests/test_backtest.py`
checks that it reproduces `project_one_county` to rounding error. Two
differences from production, both forced by the data: it scales fertility
to the observed number of infants (birth records do not reach back to
1990), and it uses the statewide survival schedule for every county.

This notebook is standalone (not part of `make run-all`). It reads raw
files and `data_interim/` outputs.
"""),
    code("""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from popfc.backtest import (
    Method,
    add_errors,
    band_misallocation,
    build_agesex_history,
    prepare_history,
    residual_net_migrants,
    run_backtest,
    run_benchmarks,
    summarize_errors,
    survival_arrays,
)
from popfc.data.census import load_cc_intercensal_agesex
from popfc.data.download import REGISTRY, refresh_one
from popfc.data.nchs_bridged import load_bridged_race_counties
from popfc.models.fertility import reference_asfr_schedule
from popfc.models.mortality import survival_rates_from_life_table
from popfc.paths import DATA_INTERIM, FULL_FIPS, PROJECT_ROOT
from popfc.special_pop import hold_special_population_outside_range, special_population_by_age

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

WASHINGTON = FULL_FIPS
TOP_CODE_AGE = 85
WINDOWS = (5, 10, 15, 20)
LAUNCH_YEARS = range(1995, 2025)
COMMON_ALL = (2010, 2020)      # launch years every window can be scored on
COMMON_5_10 = (2000, 2020)     # launch years the 5- and 10-year windows share
FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"
FIG_DIR.mkdir(exist_ok=True)

INK, MUTED, GRID = "#191919", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
WINDOW_COLOR = {5: "#84b9f3", 10: "#338ced", 15: "#1b64be", 20: "#0e3d7e"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def window_label(w: int) -> str:
    return f"{w}-year window"
"""),
    # ---------------------------------------------------------------
    md("""
## 1. Build the history: every county by sex and single year of age, 1990-2025

| Years | Source | Status |
|---|---|---|
| 1990-2009 | NCHS bridged-race intercensal estimates | published; consistent with the censuses at both ends |
| 2010-2019 | NCHS bridged-race Vintage 2020 estimates, **fitted** to the Census Bureau's intercensal 5-year age groups by sex | `controlled` |
| 2020-2025 | Census Vintage 2025 single-year-of-age file | published |

The 2010-2019 single-year figures were carried forward from the 2010
census and never revised after the 2020 census. The Census Bureau did
revise its 5-year age groups (the intercensal series). We keep the
single-year shape inside each age group and scale it to the revised group
total.
"""),
    code("""
agesex = pd.read_parquet(DATA_INTERIM / "county_agesex.parquet")
sya = agesex[(agesex["source"] == "census_sya") & (agesex["kind"] == "estimate")]
county_names = sya.groupby("geoid")["geography"].first().to_dict()

for name in sorted(REGISTRY):
    if name.startswith("nchs_bridged_") or name == "census_pep_intercensal_2010_2020_county_agesex_ny":
        refresh_one(name)
bridged = load_bridged_race_counties(county_names=county_names)
intercensal = load_cc_intercensal_agesex()
intercensal = intercensal[intercensal["kind"] == "intercensal"]

history = build_agesex_history(bridged, intercensal, sya)
history.to_parquet(DATA_INTERIM / "county_agesex_history.parquet", index=False)
print(f"history: {len(history):,} rows; {history['geoid'].nunique()} counties; "
      f"{history['year'].min()}-{history['year'].max()}")
print(history.groupby(["value_status", "source"])["year"].agg(["min", "max", "size"]).to_string())
"""),
    md("""
### 1a. Checks on the history

The loader's reading of the NCHS files is checked two ways: against the
single-county export the project already had (Washington, every cell), and
against the Census Bureau's county totals for every county.
"""),
    code("""
wonder = agesex[agesex["source"] == "cdc_bridged"][["geoid", "year", "sex", "age", "population"]]
chk = wonder.merge(bridged[["geoid", "year", "sex", "age", "population"]],
                   on=["geoid", "year", "sex", "age"], how="left", suffixes=("_export", "_nchs"))
wonder_gap = (chk["population_export"].astype(float) - chk["population_nchs"].astype(float)).abs().max()
print(f"Washington export vs NCHS files: {len(chk):,} cells, largest difference {wonder_gap:.0f}")

reconciled = pd.read_parquet(DATA_INTERIM / "population_reconciled.parquet")
hist_totals = (history.groupby(["geoid", "geography", "year"], as_index=False)["population"].sum()
               .astype({"population": float}))
cmp_tot = hist_totals.merge(
    reconciled[["geoid", "year", "population"]].rename(columns={"population": "published"}),
    on=["geoid", "year"])
cmp_tot["gap"] = cmp_tot["population"] - cmp_tot["published"].astype(float)
total_gap = cmp_tot["gap"].abs().max()
print(f"history totals vs published county totals, {cmp_tot['year'].min()}-{cmp_tot['year'].max()}: "
      f"{len(cmp_tot):,} county-years, largest difference {total_gap:.1f}")
"""),
    code("""
mid = history[history["value_status"] == "controlled"].assign(
    age_group=lambda d: np.minimum(d["age"] // 5 * 5, 85))
fit = (mid.groupby(["geoid", "geography", "year", "sex", "age_group"])[["population", "raw_population"]]
       .sum().astype(float).reset_index())
fit["factor"] = fit["population"] / fit["raw_population"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
w_raw = (bridged[(bridged["geoid"] == WASHINGTON) & (bridged["year"] >= 2005)]
         .groupby("year")["population"].sum().astype(float))
w_hist = hist_totals[(hist_totals["geoid"] == WASHINGTON) & (hist_totals["year"] >= 2005)].set_index("year")["population"]
ax.plot(w_raw.index, w_raw.values, color=ORANGE, lw=2, label="NCHS files as published")
ax.plot(w_hist.index, w_hist.values, color=INK, lw=2, label="History used here")
ax.annotate("as published\\n(never revised to\\nthe 2020 census)", (2017, w_raw[2017]), xytext=(2011.3, 60300),
            fontsize=8.5, color=INK, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
ax.set_title("Washington County total population")
ax.set_xticks(range(2005, 2026, 5))
ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
ax.legend(loc="lower left")

ax = axes[1]
last = fit[fit["year"] == fit["year"].max()]
groups = sorted(last["age_group"].unique())
ax.boxplot([100 * (last.loc[last["age_group"] == g, "factor"] - 1) for g in groups],
           positions=range(len(groups)), widths=0.55, showfliers=True,
           flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": GRAY, "markeredgecolor": GRAY},
           medianprops={"color": INK}, boxprops={"color": BLUE}, whiskerprops={"color": BLUE},
           capprops={"color": BLUE})
wl = last[last["geoid"] == WASHINGTON]
for sex, marker in (("M", "s"), ("F", "o")):
    d = wl[wl["sex"] == sex].set_index("age_group").reindex(groups)
    ax.scatter(range(len(groups)), 100 * (d["factor"] - 1), color=ORANGE, marker=marker, s=26, zorder=3,
               label=f"Washington {'men' if sex == 'M' else 'women'}")
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(range(len(groups)), [f"{g}" if g < 85 else "85+" for g in groups])
ax.set_xlabel("Age group (first age)")
ax.set_ylabel("Change made by the fit, %")
ax.set_title(f"How much the fit moved each age group in {int(last['year'].max())}, all 62 counties")
ax.legend(loc="upper right", fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "backtest_history_fit.png", bbox_inches="tight")
plt.show()

moved = last.assign(abs_pct=lambda d: 100 * (d["factor"] - 1).abs())
print(f"median absolute change to an age group in {int(last['year'].max())}: {moved['abs_pct'].median():.1f}%; "
      f"90th percentile: {moved['abs_pct'].quantile(0.9):.1f}%")
"""),
    md("""
**Reading the figure.** Left: by 2019 the unrevised series had drifted
about 500 people below the revised total for Washington County. Right: the
fit matters more by age than in total. Across counties it typically moves
an age group by a few percent, and by more than 10% for some young-adult
groups. Washington's points (orange) show where the 2020 census found more
or fewer people than the carried-forward estimates.
"""),
    # ---------------------------------------------------------------
    md("""
## 2. Set the state prison population aside

Production measures migration on the population without state prisoners
and holds the prison population at its launch-year level (Notebook 08
§1a). The back-test does the same. The state's prison counts begin in
2008; for earlier years we hold each county's prison population at its
2008 count, so prison changes before 2008 stay in measured migration.
"""),
    code("""
custody = pd.read_parquet(DATA_INTERIM / "special_population.parquet")
special = hold_special_population_outside_range(
    special_population_by_age(custody, top_code_age=TOP_CODE_AGE),
    range(int(history["year"].min()), int(history["year"].max()) + 1),
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    arrays = prepare_history(history, special, top_code_age=TOP_CODE_AGE)
for w in caught:
    print("note:", w.message)

life_tables = pd.read_parquet(DATA_INTERIM / "life_tables.parquet")
survival = survival_rates_from_life_table(
    life_tables[life_tables["source"] == "nchs_nvsr"], top_code_age=TOP_CODE_AGE)
asfr_ref = reference_asfr_schedule()

gi = {g: i for i, g in enumerate(arrays.geoids)}
prison_total = arrays.special.sum(axis=(2, 3))
print(f"counties with a state prison in any year: {(prison_total.max(axis=1) > 0).sum()}")
print("Washington County state prison population:",
      ", ".join(f"{y}: {prison_total[gi[WASHINGTON], arrays.year_index(y)]:,.0f}" for y in (2008, 2012, 2016, 2020, 2023, 2025)))
"""),
    # ---------------------------------------------------------------
    md("""
## 3. Why the window matters: Washington County's migration comes in runs

Each bar is one year's implied net migration of residents (not
prisoners): the population a year later, minus the starting population
survived one year. The horizontal lines show the average a forecast
launched in 2025 would carry forward under each window.
"""),
    code("""
s_closed, s_boundary, s_birth = survival_arrays(survival, top_code_age=TOP_CODE_AGE)
net = residual_net_migrants(arrays.residents, s_closed, s_boundary).sum(axis=2)
res_total = arrays.residents.sum(axis=(2, 3))
w_net = pd.Series(net[gi[WASHINGTON]], index=arrays.years[1:])
w_rate = 100 * w_net / res_total[gi[WASHINGTON], :-1]

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.bar(w_net.index, w_net.values, width=0.72, color=np.where(w_net.values >= 0, BLUE, ORANGE))
ax.axhline(0, color=MUTED, lw=0.8)
end = int(arrays.years[-1])
window_means = {}
for w in WINDOWS:
    mean = w_net.loc[end - w + 1: end].mean()
    window_means[w] = mean
    ax.hlines(mean, end - w + 0.5, end + 0.5, color=INK, lw=1.4, ls=(0, (4, 2)))
ax.text(0.015, 0.96, "Dashed lines: average a year over the window ending 2025\\n"
        + "\\n".join(f"  last {w:>2} years: {m:+,.0f}" for w, m in window_means.items()),
        transform=ax.transAxes, fontsize=8.5, va="top", family="monospace",
        bbox={"facecolor": "white", "edgecolor": GRID, "pad": 4})
ax.set_title("Washington County: implied net migration of residents, by year (blue = in, orange = out)")
ax.set_ylabel("People")
ax.set_xlim(arrays.years[0] + 0.3, end + 0.7)
fig.tight_layout()
fig.savefig(FIG_DIR / "backtest_washington_migration_history.png", bbox_inches="tight")
plt.show()

runs = pd.DataFrame({
    "years": ["1991-2002", "2003-2010", "2011-2020", "2021-2025"],
    "average net migrants a year": [w_net.loc[a:b].mean() for a, b in ((1991, 2002), (2003, 2010), (2011, 2020), (2021, 2025))],
    "as % of residents": [w_rate.loc[a:b].mean() for a, b in ((1991, 2002), (2003, 2010), (2011, 2020), (2021, 2025))],
}).round({"average net migrants a year": 0, "as % of residents": 2})
print(runs.to_string(index=False))
print(f"whole period {arrays.years[1]}-{end}: {w_net.mean():+,.0f} a year")
"""),
    md("""
**Reading the figure.** Washington's migration runs in stretches of
roughly a decade: out in the 1990s, in from 2003 to 2010, out again
through the 2010s, slightly in since 2021. A five-year window sees one
stretch and projects it for 25 years. The two large bars in 2023 and 2024
are the prison counts and the Census Bureau booking the Great Meadow
closure a year apart; they cancel in any average that holds both.

These figures include one thing that is not migration: Washington's death
rates run above the statewide schedule, and those extra deaths count here
as people leaving (issue #29). That shifts every bar down by a similar
amount and does not change the pattern.
"""),
    # ---------------------------------------------------------------
    md("""
## 4. Run the back-test

Seventeen methods. The first four differ only in the window and otherwise
match production. The rest change one thing at a time:

- **pooled**: a cohort's rate is its summed end population over its summed
  start population, instead of the average of yearly ratios. Averaging
  ratios of small numbers leans high.
- **prisoners not set aside**: the method before 2026-12-01.
- **half migration**: measured net migration rates cut in half.
- **no migration**: births and deaths only.
"""),
    code("""
methods = [Method(window_label(w), w) for w in WINDOWS]
methods += [Method(f"{window_label(w)}, pooled", w, pooling="ratio_of_sums") for w in WINDOWS]
methods += [Method(f"{window_label(w)}, prisoners not set aside", w, set_aside_special=False) for w in WINDOWS]
methods += [Method(f"{window_label(w)}, half migration", w, migration_weight=0.5) for w in WINDOWS]
methods += [Method("no migration", 5, migration_weight=0.0)]

totals, bands = run_backtest(arrays, survival, asfr_ref, methods, LAUNCH_YEARS)
bench_totals, bench_bands = run_benchmarks(arrays, LAUNCH_YEARS, trend_windows=(10,))
scored = add_errors(pd.concat([totals, bench_totals], ignore_index=True))
launch_pop = hist_totals.rename(columns={"year": "launch_year", "population": "launch_population"})
scored = scored.merge(launch_pop[["geoid", "launch_year", "launch_population"]], on=["geoid", "launch_year"])
age_err = band_misallocation(pd.concat([bands, bench_bands], ignore_index=True))

scored.to_parquet(DATA_INTERIM / "county_backtest_totals.parquet", index=False)
age_err.to_parquet(DATA_INTERIM / "county_backtest_age_error.parquet", index=False)
print(f"forecasts scored: {scored['actual'].notna().sum():,} county-year totals from "
      f"{scored['launch_year'].nunique()} launch years, {scored['method'].nunique()} methods")


def in_launches(d: pd.DataFrame, span: tuple[int, int]) -> pd.DataFrame:
    return d[d["launch_year"].between(*span)]


def horizon_table(d: pd.DataFrame, labels: list[str], horizons: list[int], value: str = "abs_pct_error",
                  stat: str = "mean") -> pd.DataFrame:
    t = (d[d["method"].isin(labels) & d["horizon"].isin(horizons)]
         .groupby(["method", "horizon"])[value].agg(stat).unstack("horizon"))
    return t.reindex(labels)
"""),
    # ---------------------------------------------------------------
    md("""
## 5. Result: longer windows forecast better at ten years and beyond

Two comparisons, each on launch years every method in it can use:

- **All four windows**, launch years 2010-2020 (a 20-year window needs
  history from 1990).
- **5- and 10-year windows**, launch years 2000-2020, which reach a
  20-year horizon.
"""),
    code("""
WINDOW_LABELS = [window_label(w) for w in WINDOWS]
BENCH = ["no change", "straight line, last 10 years"]
set_a = in_launches(scored, COMMON_ALL)
set_b = in_launches(scored, COMMON_5_10)
age_a = in_launches(age_err, COMMON_ALL)

tab_a = pd.concat({
    "mean absolute error, %": horizon_table(set_a, WINDOW_LABELS + BENCH, [5, 10, 15]),
    "mean error (bias), %": horizon_table(set_a, WINDOW_LABELS + BENCH, [5, 10, 15], "pct_error"),
    "age error, %": horizon_table(age_a, WINDOW_LABELS + BENCH, [5, 10, 15], "misallocated_pct"),
}, axis=1).round(2)
n_a = set_a[set_a["method"] == WINDOW_LABELS[0]].groupby("horizon")["actual"].count().loc[[5, 10, 15]]
print(f"All 62 counties, launch years {COMMON_ALL[0]}-{COMMON_ALL[1]}. "
      f"Forecasts per cell at horizons 5/10/15: {', '.join(str(int(v)) for v in n_a)}")
print(tab_a.to_string())

labels_b = [window_label(5), window_label(10)] + BENCH
tab_b = pd.concat({
    "mean absolute error, %": horizon_table(set_b, labels_b, [5, 10, 15, 20]),
    "mean error (bias), %": horizon_table(set_b, labels_b, [5, 10, 15, 20], "pct_error"),
}, axis=1).round(2)
print(f"\\nAll 62 counties, launch years {COMMON_5_10[0]}-{COMMON_5_10[1]}")
print(tab_b.to_string())
"""),
    code("""
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
by_h = set_a[set_a["actual"].notna()].groupby(["method", "horizon"])
mae = by_h["abs_pct_error"].mean().unstack("method")
bias = by_h["pct_error"].mean().unstack("method")
for ax, frame, title in ((axes[0], mae, "Typical miss: mean absolute error, %"),
                         (axes[1], bias, "Lean: mean error, % (above zero = too high)")):
    ax.plot(frame.index, frame["no change"], color=GRAY, lw=1.6, ls=(0, (4, 2)), label="no change")
    for w in WINDOWS:
        ax.plot(frame.index, frame[window_label(w)], color=WINDOW_COLOR[w], lw=2, label=window_label(w))
    ax.set_title(title)
    ax.set_xlabel("Years after launch")
    ax.set_xlim(1, 15)
axes[1].axhline(0, color=MUTED, lw=0.8)
axes[0].legend(loc="upper left", fontsize=8.5)

ax = axes[2]
age_tab = horizon_table(age_a, WINDOW_LABELS + ["no change"], [5, 10, 15], "misallocated_pct")
x = np.arange(3)
width = 0.16
for k, label in enumerate(WINDOW_LABELS + ["no change"]):
    color = GRAY if label == "no change" else WINDOW_COLOR[int(label.split("-")[0])]
    ax.bar(x + (k - 2) * (width + 0.015), age_tab.loc[label].values, width=width, color=color, label=label)
ax.set_xticks(x, ["5 years", "10 years", "15 years"])
ax.set_title("Age error: % of people in the wrong sex × age group")
ax.grid(axis="x", visible=False)
ax.legend(fontsize=8.5, loc="upper left")
fig.suptitle(f"All 62 counties, forecasts launched {COMMON_ALL[0]}-{COMMON_ALL[1]}", x=0.01, ha="left", fontsize=10)
fig.tight_layout()
fig.savefig(FIG_DIR / "backtest_error_by_horizon.png", bbox_inches="tight")
plt.show()
"""),
    code("""
def paired(d: pd.DataFrame, a: str, b: str, horizon: int) -> dict:
    wide = (d[(d["horizon"] == horizon) & d["method"].isin([a, b])]
            .pivot_table(index=["geoid", "launch_year"], columns="method", values="abs_pct_error").dropna())
    by_county = wide.groupby("geoid").mean()
    return {
        "comparison": f"{b} vs {a}", "horizon": horizon, "forecasts": len(wide),
        "share of forecasts where the longer window is closer, %": 100 * (wide[b] < wide[a]).mean(),
        "counties where the longer window is closer on average": int((by_county[b] < by_county[a]).sum()),
        "of counties": len(by_county),
    }

pairs = pd.DataFrame(
    [paired(set_a, window_label(5), window_label(w), h) for w in (10, 15, 20) for h in (5, 10)]
    + [paired(set_b, window_label(5), window_label(10), h) for h in (10, 15, 20)]
).round(1)
print(pairs.to_string(index=False))
"""),
    md("""
**Reading these results.**

- **At five years the window hardly matters.** Every window misses by
  about the same amount.
- **At ten years the five-year window is the worst of the four**, and 15
  or 20 years is the best. The paired table says the same thing county by
  county. In the longer comparison the 10-year window beats the 5-year
  window at 10, 15, and 20 years.
- **At fifteen years** the 15-year window is clearly best and the other
  three are close together, but that horizon rests on one launch year.
- **Every method leans high** for launches since 2010: New York counties
  lost more people than any of these methods expected.
- **"No change" is hard to beat on the total.** For launches since 2010
  the longer windows beat it (2.9% against 3.8% at ten years). Over
  2000-2020 the 5- and 10-year windows did not. The cohort method's clear
  advantage is the age structure, where it is more than twice as accurate
  as holding the age structure fixed.

**How much weight this can bear.** The launch years overlap: forecasts
launched in 2010 and 2011 are scored against nearly the same decade, and
all 62 counties share statewide shocks (the 2020 census, the pandemic).
So the gap between a 15-year and a 20-year window is not meaningful. The
gap between a 5-year window and either of them is consistent across both
comparisons and across most counties.
"""),
    # ---------------------------------------------------------------
    md("""
## 6. Washington County

Each panel shows the published population (black) and the forecasts a
given window would have produced from six launch years.
"""),
    code("""
w_scored = scored[scored["geoid"] == WASHINGTON]
w_actual = hist_totals[hist_totals["geoid"] == WASHINGTON].set_index("year")["population"]
SHOW_LAUNCHES = [1995, 2000, 2005, 2010, 2015, 2020]

fig, axes = plt.subplots(1, 4, figsize=(14.5, 4), sharey=True)
for ax, w in zip(axes, WINDOWS):
    ax.plot(w_actual.index, w_actual.values, color=INK, lw=2.2, zorder=3)
    d = w_scored[w_scored["method"] == window_label(w)]
    ends = []
    for launch in SHOW_LAUNCHES:
        f = d[d["launch_year"] == launch].sort_values("year")
        if f.empty:
            continue
        xs = np.r_[launch, f["year"].to_numpy()]
        ys = np.r_[w_actual[launch], f["forecast"].to_numpy()]
        ax.plot(xs, ys, color=WINDOW_COLOR[w], lw=1.5)
        ax.scatter([launch], [w_actual[launch]], color=WINDOW_COLOR[w], s=16, zorder=4)
        ends.append([ys[-1], launch, xs[-1]])
    ends.sort()
    for k in range(1, len(ends)):          # keep end labels at least 450 people apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 450)
    for y, launch, x in ends:
        ax.text(x + 0.6, y, str(launch), fontsize=8, va="center")
    ax.set_title(window_label(w))
    ax.set_xlim(1990, 2029)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
axes[0].set_ylabel("Total population")
fig.suptitle("Washington County: published population (black) and back-test forecasts, labeled by launch year",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout()
fig.savefig(FIG_DIR / "backtest_washington_forecasts.png", bbox_inches="tight")
plt.show()

w_a = in_launches(w_scored, COMMON_ALL)
w_tab = pd.concat({
    "total: mean absolute error, %": horizon_table(w_a, WINDOW_LABELS + BENCH, [5, 10, 15]),
    "total: mean error, %": horizon_table(w_a, WINDOW_LABELS + BENCH, [5, 10, 15], "pct_error"),
    "residents only: mean error, %": horizon_table(w_a, WINDOW_LABELS, [5, 10, 15], "pct_error_residents"),
    "age error, %": horizon_table(in_launches(age_err[age_err["geoid"] == WASHINGTON], COMMON_ALL),
                                  WINDOW_LABELS + ["no change"], [5, 10, 15], "misallocated_pct"),
}, axis=1).round(2)
n_w = w_a[w_a["method"] == WINDOW_LABELS[0]].groupby("horizon")["actual"].count().loc[[5, 10, 15]]
print(f"Washington County, launch years {COMMON_ALL[0]}-{COMMON_ALL[1]}. "
      f"Forecasts per cell at horizons 5/10/15: {', '.join(str(int(v)) for v in n_w)}")
print(w_tab.to_string())

fc_2025 = (w_scored[(w_scored["year"] == 2025) & w_scored["method"].isin(WINDOW_LABELS + ["no change"])
                    & w_scored["launch_year"].isin([2000, 2005, 2010, 2015, 2020])]
           .pivot(index="launch_year", columns="method", values="forecast").reindex(columns=WINDOW_LABELS + ["no change"]))
print(f"\\nForecasts of Washington County's 2025 population (published: {w_actual[2025]:,.0f})")
print(fc_2025.round(0).to_string(na_rep="—"))
"""),
    md("""
**Reading the figure.** Every window overshot Washington from launches in
2005 and 2010: each carried the 2003-2010 in-migration forward, and it
ended. The five-year window swings hardest: far too low from 2000, far
too high from 2005 and 2010. Longer windows swing less. Part of the miss
for launches before 2020 is the prison: the forecasts hold it near 2,300
and it is now 640 (the "residents only" columns leave that out).

For this one county, "no change" beat every window at ten and fifteen
years. That says how little Washington's total moved over the period.
The cohort method still wins clearly on age structure.
"""),
    # ---------------------------------------------------------------
    md("""
## 7. Which counties does the method miss?

Ten-year forecasts with the 20-year window, launch years 2010-2015. Each
dot is a county's mean absolute error; the largest are named.
"""),
    code("""
ten = set_a[(set_a["horizon"] == 10) & set_a["actual"].notna()]
c20 = (ten[ten["method"] == window_label(20)].groupby(["geoid", "geography"])
       .agg(mae=("abs_pct_error", "mean"), bias=("pct_error", "mean"), population=("actual", "mean"),
            prison_at_launch=("special_at_launch", "mean"), prison_actual=("special_actual", "mean"))
       .reset_index().sort_values("mae"))
c5 = ten[ten["method"] == window_label(5)].groupby("geoid")["abs_pct_error"].mean().rename("mae_5")
c20 = c20.merge(c5, on="geoid")
c20["county"] = c20["geography"].str.replace(" County", "", regex=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
is_w = c20["geoid"] == WASHINGTON
ax.scatter(c20.loc[~is_w, "population"], c20.loc[~is_w, "mae"], s=26, color=BLUE, alpha=0.85)
ax.scatter(c20.loc[is_w, "population"], c20.loc[is_w, "mae"], s=60, color=ORANGE, zorder=3)
for _, r in pd.concat([c20.nlargest(7, "mae"), c20[is_w]]).drop_duplicates("geoid").iterrows():
    ax.annotate(r["county"], (r["population"], r["mae"]), xytext=(5, 3), textcoords="offset points", fontsize=8.5)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
ax.set_xlabel("County population (log scale)")
ax.set_ylabel("Mean absolute error at 10 years, %")
ax.set_title("20-year window: 10-year error by county (Washington in orange)")

ax = axes[1]
lim = max(c20["mae"].max(), c20["mae_5"].max()) * 1.05
ax.plot([0, lim], [0, lim], color=MUTED, lw=0.8)
ax.scatter(c20.loc[~is_w, "mae_5"], c20.loc[~is_w, "mae"], s=26, color=BLUE, alpha=0.85)
ax.scatter(c20.loc[is_w, "mae_5"], c20.loc[is_w, "mae"], s=60, color=ORANGE, zorder=3)
ax.annotate("Washington", (c20.loc[is_w, "mae_5"].iloc[0], c20.loc[is_w, "mae"].iloc[0]),
            xytext=(6, -3), textcoords="offset points", fontsize=8.5)
ax.text(lim * 0.97, lim * 0.06, "below the line:\\n20-year window closer", ha="right", fontsize=8.5, color=INK)
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_xlabel("5-year window: mean absolute error at 10 years, %")
ax.set_ylabel("20-year window, %")
ax.set_title("Same counties, 5-year against 20-year window")
fig.tight_layout()
fig.savefig(FIG_DIR / "backtest_error_by_county.png", bbox_inches="tight")
plt.show()

worst = c20.nlargest(8, "mae")[["geography", "population", "mae", "bias", "prison_at_launch", "prison_actual"]]
print(worst.round({"population": 0, "mae": 1, "bias": 1, "prison_at_launch": 0, "prison_actual": 0}).to_string(index=False))
below = int((c20["mae"] < c20["mae_5"]).sum())
print(f"\\ncounties where the 20-year window is closer than the 5-year window at 10 years: {below} of {len(c20)}")
"""),
    md("""
**Reading the figure.** Several of the largest misses are counties where
an institution changed size after the launch year. Franklin, Seneca, and
Greene each lost a third to a half of their state prisoners, and
Jefferson is home to Fort Drum. Prison changes explain part of those
misses, not all of them. A cohort method cannot foresee such changes,
whatever the window. Washington is among the harder counties.
"""),
    # ---------------------------------------------------------------
    md("""
## 8. One change at a time
"""),
    code("""
def variant_table(d: pd.DataFrame, suffixes: dict[str, str], horizons=(5, 10, 15)) -> pd.DataFrame:
    rows = {}
    for w in WINDOWS:
        for name, suffix in suffixes.items():
            label = window_label(w) + suffix
            sub = d[(d["method"] == label) & d["horizon"].isin(horizons)]
            rows[(window_label(w), name)] = pd.concat({
                "mean absolute error, %": sub.groupby("horizon")["abs_pct_error"].mean(),
                "mean error, %": sub.groupby("horizon")["pct_error"].mean(),
            })
    return pd.DataFrame(rows).T.round(2)

print(f"All 62 counties, launch years {COMMON_ALL[0]}-{COMMON_ALL[1]}")
var_all = variant_table(set_a, {"production": "", "pooled": ", pooled", "half migration": ", half migration"})
print(var_all.to_string())
nomig = set_a[(set_a["method"] == "no migration") & set_a["horizon"].isin([5, 10, 15])]
print("\\nno migration:", nomig.groupby("horizon")["abs_pct_error"].mean().round(2).to_dict())

prison_geoids = set(arrays.geoids[prison_total.max(axis=1) >= 300])
set_p = set_a[set_a["geoid"].isin(prison_geoids)]
print(f"\\n{len(prison_geoids)} counties that have held 300 or more state prisoners, same launch years")
var_prison = variant_table(set_p, {"prisoners set aside": "", "not set aside": ", prisoners not set aside"})
print(var_prison.to_string())
state_prison = arrays.special.sum(axis=(0, 2, 3))
print("\\nstate prison population, all counties:",
      ", ".join(f"{y}: {state_prison[arrays.year_index(y)]:,.0f}" for y in (2008, 2010, 2015, 2020, 2025)))
"""),
    md("""
**Pooled rates are a small, steady gain.** At every window, pooling
lowers both the typical miss and the upward lean. The reason is
arithmetic: the average of yearly ratios of small numbers is higher than
the ratio of their sums, so averaging builds in a little growth that is
not there.

**Halving migration is not a reliable gain.** At the 10-, 15-, and
20-year windows it is worse than the measured rates. It helps only the
five-year window at ten years, which is one more sign that five years of
migration is too noisy to carry forward at full strength.

**Setting prisoners aside did not improve the back-test.** Since 2008 the
state prison population has fallen by about half, year after year. A
method that leaves prisoners in reads that as out-migration and carries
it forward, which happened to be right while the decline lasted. Holding
prisoners at the launch-year level missed it. We keep the set-aside for
the forecast, for a reason the back-test cannot score: Washington has 640
state prisoners left, and rates measured with prisoners left in would
carry the 2020-2025 drawdown of about 300 men a year forward for 25
years. The honest reading is that the
prison population is a scenario to set by hand, in either direction, and
that a flat assumption has leaned high in the past.
"""),
    # ---------------------------------------------------------------
    md("""
## 9. Where by age the forecast goes wrong: Washington, 2015 to 2025
"""),
    code("""
wb = bands[(bands["geoid"] == WASHINGTON) & (bands["launch_year"] == 2015) & (bands["horizon"] == 10)]
age_groups = sorted(wb["age_band_start"].unique())
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, sex, name in ((axes[0], "M", "Men"), (axes[1], "F", "Women")):
    d = wb[wb["sex"] == sex]
    actual = d[d["method"] == window_label(5)].set_index("age_band_start")["actual"].reindex(age_groups)
    for w in (5, 20):
        f = d[d["method"] == window_label(w)].set_index("age_band_start")["forecast"].reindex(age_groups)
        ax.plot(range(len(age_groups)), 100 * (f / actual - 1), color=WINDOW_COLOR[w], lw=2, marker="o", ms=4,
                label=window_label(w))
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(age_groups)), [str(g) if g < 85 else "85+" for g in age_groups])
    ax.set_title(f"{name}: forecast for 2025 made in 2015, % above or below published")
    ax.set_xlabel("Age group (first age)")
axes[0].set_ylabel("Error, %")
axes[0].legend(loc="upper right")
fig.tight_layout()
fig.savefig(FIG_DIR / "backtest_washington_age_error.png", bbox_inches="tight")
plt.show()
"""),
    md("""
**Reading the figure.** The 2015 forecast put too many children in 2025
(births fell after 2015), too many men aged 20 to 24, and too few women
aged 25 to 29: the ages that move most. For men aged 35 to 59 the
20-year window overshoots by 12% to 16%, and much of that is the prison:
the forecast held about 2,350 prisoners and 640 remained. Both windows
also put too many women at ages 80 and over.
"""),
    # ---------------------------------------------------------------
    md("""
## 10. How far off should we expect to be?

The back-test gives an empirical answer. Among counties of 20,000 to
150,000 people (Washington's size class), how large were the misses of the
20-year pooled method?
"""),
    code("""
RECOMMENDED = f"{window_label(20)}, pooled"
size_class = scored[scored["launch_population"].between(20_000, 150_000) & scored["actual"].notna()]
rec = in_launches(size_class[size_class["method"] == RECOMMENDED], COMMON_ALL)
spread = rec.groupby("horizon")["abs_pct_error"].quantile([0.5, 0.8, 0.9]).unstack()
spread.columns = ["half of forecasts within ±%", "80% within ±%", "90% within ±%"]
spread["forecasts"] = rec.groupby("horizon")["abs_pct_error"].size()
spread["counties"] = rec.groupby("horizon")["geoid"].nunique()
print(f"{RECOMMENDED}; counties of 20,000-150,000; launch years {COMMON_ALL[0]}-{COMMON_ALL[1]}")
print(spread.loc[[1, 3, 5, 10, 15]].round(1).to_string())

fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.fill_between(spread.index, 0, spread["80% within ±%"], color="#cce3fd", label="80% of forecasts")
ax.plot(spread.index, spread["half of forecasts within ±%"], color=BLUE, lw=2, label="half of forecasts")
ax.set_xlabel("Years after launch")
ax.set_ylabel("Absolute error, %")
ax.set_xlim(1, 15)
ax.set_title("How far forecasts landed from published totals (counties of 20,000-150,000)")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "backtest_error_spread.png", bbox_inches="tight")
plt.show()
"""),
    # ---------------------------------------------------------------
    md("""
## 11. What each window implies for Washington County from 2025

The same engine, launched from 2025 and run to 2050. The shaded band is
the 80% range from §10 around the 20-year pooled forecast; it stops at
2040 because the back-test has no evidence for this method beyond 15
years.
"""),
    code("""
forward_methods = [m for m in methods if m.set_aside_special]
fwd, _ = run_backtest(arrays, survival, asfr_ref, forward_methods, [2025], end_year=2050)
wf = fwd[fwd["geoid"] == WASHINGTON].pivot(index="year", columns="method", values="forecast")
launch_total = float(w_actual[2025])

rows = WINDOW_LABELS + [f"{l}, pooled" for l in WINDOW_LABELS] + ["no migration"]
fwd_tab = wf.loc[[2030, 2040, 2050], rows].T.round(0)
fwd_tab["change 2025-2050, %"] = (100 * (wf.loc[2050, rows] / launch_total - 1)).round(1)
print(f"Washington County, launched from {launch_total:,.0f} in 2025")
print(fwd_tab.to_string())

production = None
prod_path = DATA_INTERIM / "county_forecasts.parquet"
if prod_path.exists():
    pf = pd.read_parquet(prod_path)
    production = (pf[pf["geoid"] == WASHINGTON].groupby(["scenario", "year"])["population"].sum()
                  .astype(float).unstack("scenario"))
    print("\\nProduction forecast (Notebook 08):")
    print(production.loc[[2030, 2040, 2050]].round(0).to_string())

fig, ax = plt.subplots(figsize=(10.5, 4.8))
hist_line = w_actual.loc[2000:]
ax.plot(hist_line.index, hist_line.values, color=INK, lw=2.2, label="published")
rec_line = pd.concat([pd.Series({2025: launch_total}), wf[RECOMMENDED]])
anchors = [1, 5, 10, 15]
band = np.interp(range(1, 16), anchors, spread.loc[anchors, "80% within ±%"]) / 100
yrs = np.arange(2026, 2041)
ax.fill_between(yrs, rec_line.loc[yrs] * (1 - band), rec_line.loc[yrs] * (1 + band), color="#cce3fd",
                label="80% of past misses (20-year pooled)")
for w in WINDOWS:
    line = pd.concat([pd.Series({2025: launch_total}), wf[window_label(w)]])
    ax.plot(line.index, line.values, color=WINDOW_COLOR[w], lw=1.8, label=window_label(w))
    ax.annotate(f"{w}-year", (2050, line[2050]), xytext=(4, 0), textcoords="offset points", fontsize=8.5,
                va="center", annotation_clip=False)
ax.plot(rec_line.index, rec_line.values, color=ORANGE, lw=2.2, label="20-year window, pooled")
if production is not None:
    ax.plot(production.index, production["baseline"], color=INK, lw=1.4, ls=(0, (4, 2)),
            label="production baseline today")
ax.set_xlim(2000, 2053)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
ax.set_title("Washington County to 2050 under each migration window")
ax.legend(loc="lower left", fontsize=8.5, ncol=2)
fig.tight_layout()
fig.savefig(FIG_DIR / "backtest_washington_forward.png", bbox_inches="tight")
plt.show()
"""),
    md("""
**Reading the figure.** The window is the largest single choice in the
Washington forecast. The five-year window (what production used until
2026-12-02) carries forward the small net in-migration of 2021-2025 and
loses about 9% by 2050. Every longer window averages in the
out-migration of the 2010s and loses 14% to 18%, close to the "no
migration" path. The dashed line is today's production baseline, which
since 2026-12-02 uses the 20-year pooled window for domestic migration
and states international migration separately (Notebooks 07 and 08).
"""),
    # ---------------------------------------------------------------
    md("""
## 12. What we learned

1. **A five-year migration window is too short for a 25-year forecast.**
   Across 62 counties it is as good as any window at five years and the
   worst of the four at ten years. Fifteen and twenty years do best and
   cannot be told apart.
2. **Pooling the rates is a small, consistent improvement** at every
   window and removes most of the upward lean.
3. **For Washington County the choice moves 2050 by about 4,000 people.**
   The production baseline when this test was run (54,224, −8.6%) rested
   on 2021-2025. A 20-year window gives about 50,000 to 51,000 (−14% to
   −16%).
4. **Expect a ten-year forecast of a county this size to miss by more
   than 2% half the time and by more than 4% one time in five**, with the
   best method here. Washington has been harder than most.
5. **The method's strength is age structure, not the total.** On totals
   it beat "no change" modestly for launches since 2010 and not at all
   over 2000-2020. On who is what age it is more than twice as accurate.
6. **Institutions drive the worst misses** (Fort Drum, prison closures).
   Setting prisoners aside did not improve past accuracy, because the
   prison population fell steadily and a flat assumption missed that. It
   remains the right treatment for a prison that has already closed, and
   the prison level is best treated as an explicit scenario.

**Limits of this test.**

- It uses today's revised history. A forecaster in 2010 had earlier,
  less accurate estimates. The test scores the method, not the data
  available at the time.
- Launch years overlap and counties share statewide shocks, so the
  evidence is thinner than the number of forecasts suggests. The 15-year
  horizon rests on one launch year (2010).
- A 20-year window can only be tested from 2010 on.
- Before 2008 the prison population is held at its 2008 level.
- Fertility is scaled to infants and uses today's national age pattern;
  survival uses today's state schedule for every year. Neither affects
  cohorts already born.

**This notebook changes nothing in production.** On 2026-12-02
production adopted the 20-year pooled window and separated
international migration from it (Notebooks 07 and 08; see
`docs/changelog.md`), and scaled death rates to each county's
published deaths. The back-test scored window lengths with
international migration left in and one survival schedule; it has not
scored either later change.
"""),
    # ---------------------------------------------------------------
    md("""
## 13. Sanity checks
"""),
    code("""
assert wonder_gap == 0, "NCHS loader disagrees with the Washington export"
assert total_gap < 1.0, "history totals disagree with published county totals"
assert history["geoid"].nunique() == 62
assert not history.duplicated(["geoid", "year", "sex", "age"]).any()
assert (history["population"].astype(float) >= 0).all()
assert set(history["year"]) == set(range(1990, int(sya["year"].max()) + 1))
assert history.groupby(["geoid", "year"]).size().eq(2 * (TOP_CODE_AGE + 1)).all()
assert set(history.loc[history["value_status"] == "controlled", "year"]) == set(range(2010, 2020))

assert (arrays.residents >= 0).all() and (arrays.special >= -1e-9).all()
assert np.allclose(arrays.total.sum(axis=(2, 3)), hist_totals.pivot(index="geoid", columns="year", values="population").to_numpy())

assert scored.loc[scored["actual"].notna(), "forecast"].notna().all()
assert (scored["forecast"] > 0).all()
held = totals[totals["forecast_residents"].notna()]
assert np.allclose(held["forecast"] - held["forecast_residents"], held["special_at_launch"])

mae_10 = tab_a[("mean absolute error, %", 10)]
assert mae_10[window_label(5)] > mae_10[window_label(15)], "5-year window no longer worst vs 15 at 10 years"
assert mae_10[window_label(5)] > mae_10[window_label(20)], "5-year window no longer worse than 20 at 10 years"
assert tab_b[("mean absolute error, %", 10)][window_label(5)] > tab_b[("mean absolute error, %", 10)][window_label(10)]
age_10 = tab_a[("age error, %", 10)]
assert (age_10[WINDOW_LABELS] < 0.6 * age_10["no change"]).all(), "cohort method lost its age-structure advantage"
pooled_gain = var_all.xs("pooled", level=1)[("mean absolute error, %", 10)] - var_all.xs("production", level=1)[("mean absolute error, %", 10)]
assert (pooled_gain < 0).all(), "pooling no longer helps at 10 years"

assert wf.loc[2050, window_label(5)] > wf.loc[2050, [window_label(w) for w in (10, 15, 20)]].max()
assert abs(wf.loc[2026, window_label(5)] / launch_total - 1) < 0.02
if production is not None:
    # Production adds two things this engine lacks: international migration
    # as a stated count, and death rates at their level of the last three years.
    assert abs(wf.loc[2050, RECOMMENDED] / production.loc[2050, "baseline"] - 1) < 0.04, (
        "back-test engine with the 20-year pooled window should land near the production baseline")
print("OK — all assertions pass.")
"""),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3 (popfc)",
            "language": "python",
            "name": "popfc",
        },
        "language_info": {"name": "python"},
    }
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
