"""Generator for notebooks/07_migration.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOK_PATH = Path(__file__).parent / "07_migration.ipynb"


def md(s: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(s.strip("\n"))


CELLS = [
    md("""
# 07 — Net migration

**Goal.** Measure migration for every NY county in two parts, so the
forecast can treat them differently:

- **Domestic migration** as a rate per person by sex and single year of
  age, measured over the **20 years** before the launch year.
- **International migration** as a count of people per year, taken from
  the Census Bureau's components of change. Notebook 08 sets its future
  level as an explicit assumption.

## Why two parts

National policy can move international migration by a factor of several
within a year or two. US net international migration went from 0.4
million (2021) to 2.7 million (2024) to 1.3 million (2025). A rate
measured over any window carries the window's level forward for 25
years. Taking international migration out of the rate and stating its
future level directly makes the assumption visible and easy to change.

## Why 20 years, pooled

Notebook 14 back-tests the method for all 62 counties. A five-year window
was the least accurate of four at a 10-year horizon; 15 and 20 years did
best. Washington County's migration runs in stretches of about a decade,
and a 20-year window spans both an in-migration and an out-migration
stretch. Pooling (dividing summed populations instead of averaging yearly
ratios) was a small gain at every window.

## Method

For each county, sex, and age x, summing over the year-pairs t -> t+1 in
the window:

    m(x) = sum [P(x+1, t+1) - I(x+1, t+1)] / sum P(x, t)  -  S(x)

`P` is the July 1 population without state prisoners, `I` is net
international migrants, and `S` is the county's survival rate. The oldest
group (85+) follows the same rule with ages 84 and 85+ as the source.

`S` is the NY State schedule scaled so that the deaths it implies for the
county equal the county's published deaths (§2b). Without that step a
county whose death rates are above the state's shows the extra deaths as
out-migration.

`m` is everything that changed a cohort's size other than deaths and
international migration. It includes errors in the estimates.

## Outputs

- `data_interim/county_agesex_history.parquet` — population by county,
  sex, and single year of age, 1990 to the launch year.
- `data_interim/international_migration_history.parquet` — net
  international migration per year for every NY county, every state, and
  the US.
- `data_interim/international_age_pattern.parquet` — share of
  international migrants by sex and age.
- `data_interim/migration_by_year.parquet` — implied migrants per county
  and year in the window, split into domestic and international.
- `data_interim/survival_rates_county.parquet` — one survival schedule
  per county, scaled to its published deaths of the last three years.
  Notebook 08 forecasts with it.
- `data_interim/mortality_calibration.parquet` — the scale for each
  county and the deaths behind it.
- `data_interim/net_migration_rates.parquet` — the domestic rates.
- `data_interim/net_migration_rates_alternatives.parquet` — other sets of
  rates, for the comparisons in Notebook 08.
"""),
    # ---------------------------------------------------------------
    code("""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from popfc.backtest import build_agesex_history
from popfc.data.census import (
    full_year_components,
    load_cc_intercensal_agesex,
    load_pep_2000_2009_components,
    load_pep_2010_2020,
    load_pep_2020_plus,
)
from popfc.data.census_projections import load_national_nim_projection
from popfc.data.download import REGISTRY, refresh_one
from popfc.data.nchs_bridged import load_bridged_race_counties
from popfc.models.international import (
    INTERNATIONAL_HISTORY_COLUMNS,
    US_GEOID,
    build_international_history,
    international_age_pattern,
    international_by_age,
)
from popfc.models.migration import (
    NET_MIGRATION_RATES_COLUMNS,
    build_net_migration_rates,
    build_windowed_migration_rates,
    residual_migration_by_year,
)
from popfc.models.mortality import (
    calibrate_survival_to_deaths,
    expected_deaths,
    survival_rates_from_life_table,
)
from popfc.paths import DATA_INTERIM, FULL_FIPS, PROJECT_ROOT
from popfc.special_pop import (
    hold_special_population_outside_range,
    special_population_by_age,
    special_population_totals,
    subtract_special_population,
)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

WASHINGTON = FULL_FIPS
COHORT = {
    WASHINGTON: "Washington",
    "36091": "Saratoga",
    "36113": "Warren",
    "36083": "Rensselaer",
    "36031": "Essex",
    "36021": "Columbia",
}
TOP_CODE_AGE = 85
MIGRATION_WINDOW = 20           # year-pairs before the launch year
PREVIOUS_WINDOW = 5             # the window production used before, for comparison
PATTERN_YEARS = (2026, 2035)    # projection years that set the age pattern of international migrants
MORTALITY_YEARS = 3             # latest years of published deaths that set the forecast's death rates
STATE_SCHEDULE = "36000"

FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"
FIG_DIR.mkdir(exist_ok=True)
INK, MUTED, GRID = "#191919", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})
"""),
    # ---------------------------------------------------------------
    md("""
## 1. Population history, 1990 to the launch year

| Years | Source | Status |
|---|---|---|
| 1990-2009 | NCHS bridged-race intercensal estimates | published |
| 2010-2019 | NCHS bridged-race Vintage 2020 estimates, fitted to the Census Bureau's intercensal 5-year age groups by sex | `controlled` |
| 2020 on | Census single-year-of-age file, latest vintage | published |

Notebook 14 checks this history against published county totals.
"""),
    code("""
agesex = pd.read_parquet(DATA_INTERIM / "county_agesex.parquet")
sya = agesex[(agesex["source"] == "census_sya") & (agesex["kind"] == "estimate")]
county_names = sya.groupby("geoid")["geography"].first().to_dict()

for name in sorted(REGISTRY):
    if (name.startswith("nchs_bridged_")
            or name in ("census_pep_intercensal_2010_2020_county_agesex_ny",
                        "census_pep_v2009_county_alldata", "census_natproj_2023_nim_mid")):
        refresh_one(name)
bridged = load_bridged_race_counties(county_names=county_names)
intercensal = load_cc_intercensal_agesex()
intercensal = intercensal[intercensal["kind"] == "intercensal"]

history = build_agesex_history(bridged, intercensal, sya)
history.to_parquet(DATA_INTERIM / "county_agesex_history.parquet", index=False)
LAUNCH_YEAR = int(history["year"].max())
WINDOW_YEARS = range(LAUNCH_YEAR - MIGRATION_WINDOW, LAUNCH_YEAR + 1)
print(f"history: {len(history):,} rows; {history['geoid'].nunique()} counties; "
      f"{history['year'].min()}-{LAUNCH_YEAR}")
print(f"migration window: {WINDOW_YEARS[0]}-{WINDOW_YEARS[-1]} ({MIGRATION_WINDOW} year-pairs)")
print(history[history["year"].isin(WINDOW_YEARS)]
      .groupby(["value_status", "source"])["year"].agg(["min", "max"]).to_string())
"""),
    md("""
### 1a. Set state prisoners aside

A prison that shrinks or closes looks like out-migration to this method
(§3b). We subtract the state prison population (NYS DOCCS counts) from
each year before measuring. The counts begin in 2008; for earlier years in
the window we hold each county at its 2008 count, so a change in the
prison population before 2008 stays in measured migration.
"""),
    code("""
custody = pd.read_parquet(DATA_INTERIM / "special_population.parquet")
special = special_population_by_age(custody, top_code_age=TOP_CODE_AGE)
first_count_year = int(special["year"].min())
special_window = hold_special_population_outside_range(special, WINDOW_YEARS)
special_window = special_window[special_window["year"].isin(WINDOW_YEARS)]
special_totals = special_population_totals(special_window)

pop_total = history.loc[history["year"].isin(WINDOW_YEARS),
                        ["geoid", "geography", "year", "sex", "age", "population"]]
pop = subtract_special_population(pop_total, special_window)
removed = (pop_total.groupby(["geoid", "year"])["population"].sum().astype(float)
           - pop.groupby(["geoid", "year"])["population"].sum().astype(float))
print(f"state prison counts begin in {first_count_year}; "
      f"{sum(y < first_count_year for y in WINDOW_YEARS)} window years use the {first_count_year} count")
print(f"prison population removed in {removed[removed > 0].index.get_level_values('geoid').nunique()} counties")
print("Washington, state prisoners by year:")
print(removed.loc[WASHINGTON].round(0).astype(int).to_frame("prisoners").T.to_string())

lt = pd.read_parquet(DATA_INTERIM / "life_tables.parquet")
survival = survival_rates_from_life_table(lt[lt["source"] == "nchs_nvsr"], top_code_age=TOP_CODE_AGE)
"""),
    # ---------------------------------------------------------------
    md("""
## 2. International migration history

The Census Bureau publishes net international migration per county and
year as one of its components of change. Each vintage covers one stretch
of years, and the Bureau did not revise a decade's components after the
next census, so we take each stretch from the vintage that published it:

| Years ending July 1 | Vintage |
|---|---|
| 2001-2009 | Vintage 2009 |
| 2010 | estimated: no vintage covers July 2009 to March 2010 |
| 2011-2020 | Vintage 2020 |
| 2021 on | latest vintage |

These county figures are the Bureau's allocation of a national estimate
to counties. They are not counts of people.
"""),
    code("""
components_all = pd.concat([
    load_pep_2000_2009_components(state_filter=None),
    load_pep_2010_2020(state_filter=None)["components"],
    load_pep_2020_plus(state_filter=None)["components"],
], ignore_index=True)
components_intl = components_all[
    (components_all["measure"] == "international_mig")
    & ((components_all["state_fips"] == "36") | (components_all["county_fips"] == "000"))
]
intl_history = build_international_history(components_intl)
assert list(intl_history.columns) == INTERNATIONAL_HISTORY_COLUMNS
intl_history.to_parquet(DATA_INTERIM / "international_migration_history.parquet", index=False)

print(f"international migration history: {len(intl_history):,} rows; "
      f"{intl_history['year'].min()}-{intl_history['year'].max()}")
print(intl_history.groupby(["value_status", "vintage"])["year"].agg(["min", "max", "size"]).to_string())
print()
est = intl_history[(intl_history["geoid"] == WASHINGTON) & (intl_history["value_status"] == "estimated")]
for _, r in est.iterrows():
    print(f"Washington {r['year']} (estimated): {r['international_mig']:.1f} = {r['notes']}")
print()
show_ids = {US_GEOID: "United States", "36000": "New York State", **{g: n + " County" for g, n in COHORT.items()}}
wide = (intl_history[intl_history["geoid"].isin(show_ids)]
        .assign(name=lambda d: d["geoid"].map(show_ids))
        .pivot(index="year", columns="name", values="international_mig")[list(show_ids.values())])
print("Net international migration, years ending July 1:")
print(wide.round(0).astype(int).to_string())
"""),
    code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (gid, title, scale, unit) in zip(axes, [
        (US_GEOID, "United States", 1e6, "millions"),
        ("36000", "New York State", 1e3, "thousands"),
        (WASHINGTON, "Washington County", 1, "people")]):
    d = intl_history[intl_history["geoid"] == gid].sort_values("year")
    filled = d["value_status"] == "estimated"
    ax.bar(d["year"], d["international_mig"] / scale, color=BLUE, width=0.75)
    ax.bar(d.loc[filled, "year"], d.loc[filled, "international_mig"] / scale, color="white",
           edgecolor=BLUE, width=0.75, hatch="///", label="estimated by us")
    ax.set_title(f"{title} ({unit})")
    ax.set_xlabel("year ending July 1")
    ax.axhline(0, color=INK, lw=0.6)
axes[0].legend(loc="upper left")
fig.suptitle("Net international migration per year", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig(FIG_DIR / "migration_international_history.png", bbox_inches="tight")
plt.show()
"""),
    md("""
### 2a. Age and sex of international migrants

The county figures have no age detail. We take the age and sex pattern
from the Census Bureau's 2023 National Population Projections, which
project net international migration by sex and single year of age. The
pattern is national: we assume a county's international migrants have
the national mix of ages. The shares are negative at some older ages,
where more people leave the country than arrive.
"""),
    code("""
nim_projection = load_national_nim_projection()
pattern = international_age_pattern(nim_projection, years=PATTERN_YEARS, top_code_age=TOP_CODE_AGE)
pattern.to_parquet(DATA_INTERIM / "international_age_pattern.parquet", index=False)
by_sex = pattern.groupby("sex")["share"].sum()
print(f"age pattern from projection years {PATTERN_YEARS[0]}-{PATTERN_YEARS[1]}: "
      f"{100 * by_sex['M']:.1f}% male, {100 * by_sex['F']:.1f}% female")
bands = pattern.assign(band=pd.cut(pattern["age"], [-1, 17, 24, 34, 44, 64, 200],
                                   labels=["0-17", "18-24", "25-34", "35-44", "45-64", "65+"]))
print("share of net international migrants by age group (%):")
print((100 * bands.groupby("band", observed=True)["share"].sum()).round(1).to_frame("share").T.to_string())

fig, ax = plt.subplots(figsize=(9, 3.6))
for sex, color, label in (("M", BLUE, "men"), ("F", ORANGE, "women")):
    s = pattern[pattern["sex"] == sex].sort_values("age")
    ax.plot(s["age"], 100 * s["share"], color=color, lw=2, label=label)
ax.axhline(0, color=INK, lw=0.6)
ax.set_xlabel("age at the end of the year (85 = 85 and over)")
ax.set_ylabel("% of all net international migrants")
ax.set_title("Age pattern applied to each county's international migrants")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "migration_international_age_pattern.png", bbox_inches="tight")
plt.show()

ny_counties = intl_history[intl_history["geoid"].isin(pop["geoid"].unique())]
intl_by_age = international_by_age(ny_counties, pattern)
check = intl_by_age.groupby(["geoid", "year"])["migrants"].sum()
want = ny_counties.set_index(["geoid", "year"])["international_mig"].astype(float)
assert np.allclose(check.reindex(want.index), want), "ages do not sum to the county total"
"""),
    # ---------------------------------------------------------------
    md("""
## 2b. Survival: the state schedule scaled to each county's deaths

Life tables exist for New York State, not for its counties. Applied to a
county's population, the state schedule implies a number of deaths. For
many counties that number is far from the deaths the Census Bureau
publishes. Over the last three years published deaths were about 40%
below the implied number in Manhattan, about 25% above it in Montgomery
and Chemung, and 16% above it in Washington County.

We keep the state's age pattern and scale its level, one number `k` per
county: survival becomes `S(x) ** k`, which multiplies the death rate at
every age by about `k`. We choose `k` so that implied deaths equal
published deaths. This is the same idea as the fertility schedule
(national age pattern, county level).

We do it twice, for two uses:

- **Measuring past migration**: `k` matches the county's deaths summed
  over the window. Migration is what is left of a cohort's change after
  deaths, so the deaths have to be the ones that happened.
- **The forecast**: `k` matches the deaths of the last three years.
  The forecast then starts from today's death rates, as it starts from
  today's fertility.

Published deaths are for all residents, so we calibrate on the full
population (prisoners included).
"""),
    code("""
ny_counties = components_all[(components_all["state_fips"] == "36") & (components_all["county_fips"] != "000")]
deaths_pub = full_year_components(ny_counties, "deaths")
births_pub = full_year_components(ny_counties, "births")
hist_total = history[["geoid", "geography", "year", "sex", "age", "population"]]

# No vintage covers the year ending July 1, 2010 in full, so it has no published deaths.
window_death_years = [y for y in WINDOW_YEARS[1:] if y in set(deaths_pub["year"])]
forecast_death_years = list(range(LAUNCH_YEAR - MORTALITY_YEARS + 1, LAUNCH_YEAR + 1))

survival_window, cal_window = calibrate_survival_to_deaths(
    hist_total, deaths_pub, births_pub, survival, years=window_death_years,
    reference_geoid=STATE_SCHEDULE, top_code_age=TOP_CODE_AGE)
survival_forecast, cal_forecast = calibrate_survival_to_deaths(
    hist_total, deaths_pub, births_pub, survival, years=forecast_death_years,
    reference_geoid=STATE_SCHEDULE, top_code_age=TOP_CODE_AGE)
calibration = pd.concat([
    cal_window.assign(use="measuring migration"),
    cal_forecast.assign(use="forecast"),
], ignore_index=True)
survival_forecast.to_parquet(DATA_INTERIM / "survival_rates_county.parquet", index=False)
calibration.to_parquet(DATA_INTERIM / "mortality_calibration.parquet", index=False)

print(f"years of published deaths in the window: {len(window_death_years)} "
      f"({window_death_years[0]}-{window_death_years[-1]}, without "
      f"{sorted(set(WINDOW_YEARS[1:]) - set(window_death_years))})")
print(f"forecast schedule calibrated on {forecast_death_years[0]}-{forecast_death_years[-1]}")
print()
scale = calibration.pivot(index="geoid", columns="use", values="mortality_scale")
show = cal_forecast.set_index("geoid").loc[list(COHORT), ["published_deaths", "reference_deaths"]]
show = show.rename(columns={
    "published_deaths": f"published deaths {forecast_death_years[0]}-{forecast_death_years[-1]}",
    "reference_deaths": "deaths the state schedule implies",
})
show["scale k, forecast"] = scale.loc[list(COHORT), "forecast"]
show["scale k, measuring migration"] = scale.loc[list(COHORT), "measuring migration"]
show.insert(0, "county", pd.Series(COHORT))
print(show.to_string(float_format=lambda x: f"{x:,.3f}" if x < 10 else f"{x:,.0f}"))
print()
print("scale k across the 62 counties:")
print(scale.describe().loc[["min", "25%", "50%", "75%", "max"]].round(3).to_string())
"""),
    code("""
# Plausibility: does the scale vary across counties the way death rates are known to?
names = cal_forecast.set_index("geoid")["geography"].str.replace(" County", "")
order = scale["forecast"].sort_values().index
fig, ax = plt.subplots(figsize=(8.5, 12))
ypos = np.arange(len(order))
ax.hlines(ypos, scale.loc[order, "measuring migration"], scale.loc[order, "forecast"], color=GRID, lw=2)
ax.plot(scale.loc[order, "measuring migration"], ypos, "o", color=GRAY, ms=5,
        label=f"deaths of {window_death_years[0]}-{window_death_years[-1]} (measuring migration)")
ax.plot(scale.loc[order, "forecast"], ypos, "o", color=BLUE, ms=5,
        label=f"deaths of {forecast_death_years[0]}-{forecast_death_years[-1]} (forecast)")
ax.axvline(1.0, color=INK, lw=0.8)
ax.set_yticks(ypos)
ax.set_yticklabels([names[g] for g in order], fontsize=7.5)
for tick, g in zip(ax.get_yticklabels(), order):
    if g in COHORT:
        tick.set_fontweight("bold")
        tick.set_color(ORANGE)
ax.set_ylim(-1, len(order))
ax.set_xlabel("death rates relative to the NY State schedule (k); 1.0 = state")
ax.set_title("Death rates by county relative to the state schedule\\n(the six forecast counties in orange)")
ax.legend(loc="lower right", fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "mortality_scale_by_county.png", bbox_inches="tight")
plt.show()

# Published deaths against what each schedule implies, year by year.
death_years = sorted(set(deaths_pub["year"]) & set(range(WINDOW_YEARS[1], LAUNCH_YEAR + 1)))
implied = {
    "state schedule": expected_deaths(hist_total, births_pub, survival, years=death_years,
                                      top_code_age=TOP_CODE_AGE, reference_geoid=STATE_SCHEDULE),
    "scaled to the window's deaths": expected_deaths(hist_total, births_pub, survival_window,
                                                     years=death_years, top_code_age=TOP_CODE_AGE),
    "scaled to the last three years (forecast)": expected_deaths(
        hist_total, births_pub, survival_forecast, years=death_years, top_code_age=TOP_CODE_AGE),
}
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
line_styles = [(GRAY, "--"), (ORANGE, "-"), (BLUE, "-")]
for ax, (g, name) in zip(axes.ravel(), COHORT.items()):
    d = deaths_pub[(deaths_pub["geoid"] == g) & deaths_pub["year"].isin(death_years)]
    ax.bar(d["year"], d["value"], color="#d9d9d9", width=0.8, label="published deaths")
    for (label, frame), (color, ls) in zip(implied.items(), line_styles):
        f = frame[frame["geoid"] == g]
        ax.plot(f["year"], f["expected_deaths"], color=color, ls=ls, lw=1.8, marker="o", ms=3, label=label)
    ax.set_title(f"{name} County")
    ax.set_ylim(0, None)
    ax.set_xticks(range(death_years[0], death_years[-1] + 1, 4))
axes[0, 0].legend(fontsize=8, loc="lower right", frameon=True, framealpha=0.9)
fig.suptitle("Deaths per year: published, and what each survival schedule implies "
             "(the year ending July 2010 has no published figure)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(FIG_DIR / "mortality_deaths_check.png", bbox_inches="tight")
plt.show()
"""),
    md("""
**Reading the charts.** The scale follows a known pattern: death rates
well below the state schedule in New York City and its suburbs, above it
in much of upstate. The gap between the two dots is how far a county's
recent death rates are from its 20-year average, relative to the same
schedule. Downstate the recent dot is lower (death rates have fallen);
for Washington and several other upstate counties it is higher.

In the six panels the scaled lines pass through the published bars on
average by construction. One number per county cannot follow single
years: the pandemic years (2021 and 2022) sit above the line.
"""),
    md("""
## 3. Domestic migration rates

`build_windowed_migration_rates` pools the window's year-pairs and removes
international migrants first. For comparison we also compute the rate the
forecast used before (five year-pairs, yearly ratios averaged,
international migration left in) and the 20-year rate with international
migration left in.
"""),
    code("""
m = build_windowed_migration_rates(
    pop, survival_window, launch_year=LAUNCH_YEAR, window=MIGRATION_WINDOW,
    international=intl_by_age, top_code_age=TOP_CODE_AGE, state_geoid=None,
)
prison_counties = set(special_totals.loc[special_totals["population"] > 0, "geoid"])
m["notes"] = m["notes"].where(
    ~m["geoid"].isin(prison_counties),
    m["notes"] + "; state prison population (NYS DOCCS) removed before measuring",
)
m_total_window = build_windowed_migration_rates(
    pop, survival_window, launch_year=LAUNCH_YEAR, window=MIGRATION_WINDOW,
    top_code_age=TOP_CODE_AGE, state_geoid=None)
recent = pop[pop["year"] >= LAUNCH_YEAR - PREVIOUS_WINDOW]
m_previous = build_net_migration_rates(recent, survival, top_code_age=TOP_CODE_AGE, state_geoid=STATE_SCHEDULE)
# Two more sets for Notebook 08's comparisons: domestic rates measured against
# the unscaled state schedule (the method before the deaths calibration), and
# against the forecast schedule (so deaths and migration offset exactly).
m_state_schedule = build_windowed_migration_rates(
    pop, survival, launch_year=LAUNCH_YEAR, window=MIGRATION_WINDOW,
    international=intl_by_age, top_code_age=TOP_CODE_AGE, state_geoid=STATE_SCHEDULE)
m_forecast_schedule = build_windowed_migration_rates(
    pop, survival_forecast, launch_year=LAUNCH_YEAR, window=MIGRATION_WINDOW,
    international=intl_by_age, top_code_age=TOP_CODE_AGE, state_geoid=None)

print(f"net_migration_rates rows: {len(m):,}  ({m['geoid'].nunique()} counties)")
print("year_basis:", m["year_basis"].iloc[0])
print("notes:", m.loc[m["geoid"] == WASHINGTON, "notes"].iloc[0])
print()
print("m_rate summary (all county-sex-age cells):")
print(m["m_rate"].astype(float).describe().to_string())
"""),
    code("""
latest = pop[pop["year"] == LAUNCH_YEAR]

def implied_migrants(rates: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    \"\"\"People per year a set of rates implies on the launch-year population.\"\"\"
    src = (base.groupby(["geoid", "sex", "age"])["population"].sum().astype(float)
           .rename("source_pop").reset_index().rename(columns={"age": "source_age"}))
    closed = rates[rates["band_type"] == "closed"].merge(src, on=["geoid", "sex", "source_age"], how="left")
    top = base[base["age"] >= TOP_CODE_AGE - 1].groupby(["geoid", "sex"])["population"].sum()
    top = top.astype(float).rename("source_pop").reset_index()
    boundary = rates[rates["band_type"] == "boundary"].merge(top, on=["geoid", "sex"], how="left")
    out = pd.concat([closed, boundary], ignore_index=True)
    out["migrants"] = out["m_rate"].astype(float) * out["source_pop"]
    return out

imp = {
    f"previous: {PREVIOUS_WINDOW}-year window, international left in, state schedule": implied_migrants(m_previous, latest),
    f"{MIGRATION_WINDOW}-year window, international left in": implied_migrants(m_total_window, latest),
    f"{MIGRATION_WINDOW}-year window, domestic only (used)": implied_migrants(m, latest),
    f"{MIGRATION_WINDOW}-year window, domestic only, state schedule": implied_migrants(m_state_schedule, latest),
}
cmp_rates = pd.DataFrame({k: v.groupby("geoid")["migrants"].sum() for k, v in imp.items()}).loc[list(COHORT)]
cmp_rates.insert(0, "county", pd.Series(COHORT))
print(f"Net migrants per year each set of rates implies on the {LAUNCH_YEAR} population:")
print(cmp_rates.to_string(float_format=lambda x: f"{x:+,.0f}"))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
styles = [(GRAY, 1.4, "--"), (ORANGE, 1.6, "-"), (BLUE, 2.0, "-"), (INK, 1.0, ":")]
for ax, sex in zip(axes, ("M", "F")):
    for (label, frame), (color, lw, ls) in zip(imp.items(), styles):
        f = frame[(frame["geoid"] == WASHINGTON) & (frame["sex"] == sex)
                  & (frame["band_type"] == "closed")].sort_values("age")
        ax.plot(f["age"], f["migrants"].rolling(5, center=True, min_periods=1).mean(),
                color=color, lw=lw, ls=ls, label=label)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_title(f"Washington County — net migrants per year by age, {'men' if sex == 'M' else 'women'}")
    ax.set_xlabel("age at the end of the year (5-year centered mean)")
axes[0].set_ylabel("people per year")
axes[0].legend(fontsize=8.5, loc="lower right")
fig.tight_layout()
fig.savefig(FIG_DIR / "migration_washington_rates_by_age.png", bbox_inches="tight")
plt.show()
"""),
    md("""
### 3a. Migration year by year

The residual method also gives the net migrants each year-pair implies.
The bars below show the domestic part (what the rates carry forward) and
the international part (what Notebook 08 replaces with an assumption).
Single years are noisy: the estimates are revised, and the prison counts
are for March 31 while the population is for July 1. The window average
is what matters.
"""),
    code("""
by_year = residual_migration_by_year(
    pop, survival_window, launch_year=LAUNCH_YEAR, window=MIGRATION_WINDOW,
    international=intl_by_age, top_code_age=TOP_CODE_AGE, state_geoid=None,
)
by_year.to_parquet(DATA_INTERIM / "migration_by_year.parquet", index=False)

w = by_year[by_year["geoid"] == WASHINGTON]
print("Washington County — implied net migrants by year (state prisoners set aside):")
print(w[["year", "net_migrants", "international_migrants", "domestic_migrants"]]
      .round(0).astype(int).set_index("year").T.to_string())
avg = by_year.groupby("geoid")[["net_migrants", "international_migrants", "domestic_migrants"]].mean()
avg5 = (by_year[by_year["year"] > LAUNCH_YEAR - PREVIOUS_WINDOW]
        .groupby("geoid")[["net_migrants", "international_migrants", "domestic_migrants"]].mean())
tab = avg.loc[list(COHORT)].add_suffix(f"_{MIGRATION_WINDOW}yr").join(
    avg5.loc[list(COHORT)].add_suffix(f"_{PREVIOUS_WINDOW}yr"))
tab.insert(0, "county", pd.Series(COHORT))
print()
print("Average per year over the window and over the last five years:")
print(tab.to_string(float_format=lambda x: f"{x:+,.0f}"))

fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
for ax, (gid, name) in zip(axes.flatten(), COHORT.items()):
    d = by_year[by_year["geoid"] == gid].sort_values("year")
    dom, intl = d["domestic_migrants"].to_numpy(), d["international_migrants"].to_numpy()
    ax.bar(d["year"], dom, color=BLUE, width=0.75, label="domestic (and everything else)")
    stacked = np.sign(dom) == np.sign(intl)
    ax.bar(d["year"], intl, bottom=np.where(stacked, dom, 0.0), color=ORANGE, width=0.75,
           edgecolor="white", linewidth=1.0, label="international")
    ax.axhline(0, color=INK, lw=0.6)
    ax.axhline(dom.mean(), color=BLUE, lw=1.2, ls="--")
    ax.set_title(f"{name} County — domestic average {dom.mean():+,.0f} a year")
    ax.xaxis.set_major_locator(plt.MultipleLocator(5))
axes[0, 0].legend(fontsize=8.5, loc="lower left")
for ax in axes[:, 0]:
    ax.set_ylabel("people per year")
for ax in axes[-1]:
    ax.set_xlabel("year ending July 1 (dashed = window average)")
fig.tight_layout()
fig.savefig(FIG_DIR / "migration_by_year.png", bbox_inches="tight")
plt.show()
"""),
    md("""
### 3b. What setting prisoners aside changes

Great Meadow Correctional Facility in Washington County emptied between
2022 and late 2024. Measured on the total population, the fall in the
prison population reads as men leaving, and the forecast would repeat it
every year to 2050. The table applies rates measured both ways to the
launch-year population. Counties without a state prison are unchanged.
"""),
    code("""
m_with_prisoners = build_windowed_migration_rates(
    pop_total, survival_window, launch_year=LAUNCH_YEAR, window=MIGRATION_WINDOW,
    international=intl_by_age, top_code_age=TOP_CODE_AGE, state_geoid=None,
)
before = implied_migrants(m_with_prisoners, pop_total[pop_total["year"] == LAUNCH_YEAR])
after = implied_migrants(m, latest)
prison_wide = (special_totals.pivot(index="geoid", columns="year", values="population")
               .reindex(columns=[WINDOW_YEARS[0], LAUNCH_YEAR]).fillna(0.0))
prison_change = (prison_wide[LAUNCH_YEAR] - prison_wide[WINDOW_YEARS[0]]) / MIGRATION_WINDOW
cmp_rows = []
for g, name in COHORT.items():
    row = {"geoid": g, "county": name, "prison_change_per_yr": float(prison_change.get(g, 0.0))}
    for label, frame in (("prisoners_left_in", before), ("prisoners_set_aside", after)):
        f = frame[frame["geoid"] == g]
        for sex in ("M", "F"):
            row[f"{label}_{sex}"] = f.loc[f["sex"] == sex, "migrants"].sum()
    cmp_rows.append(row)
basis_cmp = pd.DataFrame(cmp_rows)
print(f"Implied domestic migrants per year (rates x {LAUNCH_YEAR} population):")
print(basis_cmp.to_string(index=False, float_format=lambda x: f"{x:+,.0f}"))

wrow = basis_cmp.set_index("geoid").loc[WASHINGTON]
no_prison = basis_cmp[~basis_cmp["geoid"].isin(prison_wide[(prison_wide > 0).any(axis=1)].index)]
assert np.allclose(no_prison["prisoners_left_in_M"], no_prison["prisoners_set_aside_M"])
assert wrow["prisoners_set_aside_M"] > wrow["prisoners_left_in_M"], (
    "setting prisoners aside should raise Washington's measured migration of men")
"""),
    # ---------------------------------------------------------------
    md("""
## 4. Checks on the rates

A rate of 0.20 means a fifth of that sex and age moved (net) in a year,
which is rarely plausible. We count the cells beyond that, and compare
with the previous five-year rates to show what pooling 20 years does to
the noise.
"""),
    code("""
M_RATE_THRESH = 0.20

def flagged(rates: pd.DataFrame) -> pd.DataFrame:
    return rates[rates["m_rate"].astype(float).abs() > M_RATE_THRESH]

total_cells = int(m["m_rate"].notna().sum())
out_new, out_prev = flagged(m), flagged(m_previous)
print(f"cells with |rate| > {M_RATE_THRESH:.0%}, of {total_cells:,}:")
print(f"  previous {PREVIOUS_WINDOW}-year rates: {len(out_prev):>4}")
print(f"  {MIGRATION_WINDOW}-year pooled domestic rates: {len(out_new):>4}")
print()
print("counties with the most flagged cells (new rates):")
print(out_new.groupby("geography").size().sort_values(ascending=False).head(10).to_string())
print()
for g, name in COHORT.items():
    print(f"  {name:<12} ({g}): previous {(out_prev['geoid'] == g).sum():>3}, new {(out_new['geoid'] == g).sum():>3}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
bins = np.linspace(-0.3, 0.3, 61)
axes[0].hist(m_previous["m_rate"].astype(float).clip(-0.3, 0.3), bins=bins, color=GRAY, alpha=0.9,
             label=f"previous {PREVIOUS_WINDOW}-year rates")
axes[0].hist(m["m_rate"].astype(float).clip(-0.3, 0.3), bins=bins, color=BLUE, alpha=0.75,
             label=f"{MIGRATION_WINDOW}-year pooled domestic rates")
for x in (-M_RATE_THRESH, M_RATE_THRESH):
    axes[0].axvline(x, color=ORANGE, lw=1.0, ls="--")
axes[0].set_xlabel("net migration rate per person per year (clipped at ±0.30)")
axes[0].set_ylabel("county-sex-age cells")
axes[0].set_title("All 62 counties — distribution of rates")
axes[0].legend()

for sex, color, label in (("M", BLUE, "men"), ("F", ORANGE, "women")):
    s = m[(m["geoid"] == WASHINGTON) & (m["sex"] == sex) & (m["band_type"] == "closed")].sort_values("age")
    axes[1].plot(s["age"], 100 * s["m_rate"].astype(float), color=color, lw=1.0, alpha=0.45)
    axes[1].plot(s["age"], 100 * s["m_rate"].astype(float).rolling(5, center=True, min_periods=1).mean(),
                 color=color, lw=2.0, label=label)
axes[1].axhline(0, color=INK, lw=0.6)
axes[1].set_xlabel("age at the end of the year (thin = each age, thick = 5-year centered mean)")
axes[1].set_ylabel("% of the cohort per year")
axes[1].set_title("Washington County — domestic migration rate by age")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "migration_rate_checks.png", bbox_inches="tight")
plt.show()
"""),
    # ---------------------------------------------------------------
    md("""
## 5. Assertions and save
"""),
    code("""
def qa(m: pd.DataFrame) -> None:
    assert list(m.columns) == NET_MIGRATION_RATES_COLUMNS
    assert m["geoid"].nunique() == 62
    assert set(m["sex"].unique()) == {"M", "F"}
    assert (m.groupby(["geoid", "sex"]).size() == TOP_CODE_AGE).all()   # 84 closed + 1 boundary
    assert m["m_rate"].notna().all()
    assert (m["n_year_pairs"] == MIGRATION_WINDOW).all()
    assert m["notes"].str.contains("international migration removed").all()

    # Domestic plus international equals the total residual, county by county.
    assert np.allclose(by_year["domestic_migrants"] + by_year["international_migrants"],
                       by_year["net_migrants"])
    # Removing international migration lowers the rate wherever the county's
    # international migration over the window is positive.
    dom = implied_migrants(m, latest).groupby("geoid")["migrants"].sum()
    tot = implied_migrants(m_total_window, latest).groupby("geoid")["migrants"].sum()
    window_intl = by_year.groupby("geoid")["international_migrants"].sum()
    positive = window_intl[window_intl > 0].index
    assert (dom.loc[positive] < tot.loc[positive]).all()
    # The pooled rates reproduce the window: applied to each year's starting
    # population they return the window's domestic migrants.
    applied = 0.0
    for year in WINDOW_YEARS[:-1]:
        f = implied_migrants(m[m["geoid"] == WASHINGTON], pop[(pop["year"] == year) & (pop["geoid"] == WASHINGTON)])
        applied += f["migrants"].sum()
    measured = by_year.loc[by_year["geoid"] == WASHINGTON, "domestic_migrants"].sum()
    assert abs(applied - measured) < 1e-6 * max(1.0, abs(measured)) + 1e-6, (applied, measured)
    print("OK — all checks pass.")

qa(m)

out_path = DATA_INTERIM / "net_migration_rates.parquet"
m.to_parquet(out_path, index=False)
print(f"wrote {out_path}  ({len(m):,} rows)")

# The two comparison sets, so Notebook 08 can show what each change does to the forecast.
alternatives = pd.concat([
    m_previous.assign(variant="previous_window_total"),
    m_total_window.assign(variant="window_total"),
    m_state_schedule.assign(variant="domestic_state_schedule"),
    m_forecast_schedule.assign(variant="domestic_forecast_schedule"),
], ignore_index=True)
alt_path = DATA_INTERIM / "net_migration_rates_alternatives.parquet"
alternatives.to_parquet(alt_path, index=False)
print(f"wrote {alt_path}  ({len(alternatives):,} rows)")
"""),
    # ---------------------------------------------------------------
    md("""
## Limits

- **County international figures are allocations**, and the Census
  Bureau changed how it estimates international migration in Vintage
  2024. The jump in Washington County from about 13 a year in the 2010s
  to 162 in 2024 is partly real and partly method.
- **The age pattern is national.** A county whose international
  migrants are mostly farm workers or mostly students has a different
  mix.
- **The prison population before 2008** is held at its 2008 level.
- **One scale per county for death rates.** The scale moves every age
  and both sexes together and keeps the state's age pattern. A county
  whose death rates differ from the state's at some ages more than
  others still shows that difference as migration at those ages.
- **The scale for measuring migration is a 20-year average.** Death
  rates fell over the window and spiked in 2021 and 2022, so single
  years in §3a carry some deaths as migration; the window total does not.
- **The scale depends on the population estimates by age**, most of all
  at ages 85 and over, where most deaths occur.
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
