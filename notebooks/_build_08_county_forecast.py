"""Generator for notebooks/08_county_forecast.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOK_PATH = Path(__file__).parent / "08_county_forecast.ipynb"


def md(s: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(s.strip("\n"))


CELLS = [
    md("""
# 08 — County Forecast (Phase 3 deliverable)

**Goal.** Run the cohort-component engine from the launch year to
2050 for Washington County and the 5 validation-cohort counties, under
three scenarios (low / baseline / high), and compare against the
Cornell PAD projection benchmark.

**Launch rule.** The forecast launches from the **latest year for which
the Census Bureau has published a county total** (2025 under Vintage
2025), and the launch population sums to that published total. §1b
builds the launch population with `popfc.launch` and records, for every
value, whether it is `observed`, `controlled` (published detail scaled
to a newer published total), or `estimated` (older detail aged forward
by the engine, then scaled to the published total).

## Inputs

All produced by earlier Phase-3 notebooks:

| File                                | From notebook |
|-------------------------------------|---------------|
| `data_interim/survival_rates.parquet`        | 06 |
| `data_interim/asfr.parquet`                  | 05 |
| `data_interim/survival_rates_county.parquet` (survival scaled to each county's deaths) | 07 |
| `data_interim/mortality_calibration.parquet` | 07 |
| `data_interim/net_migration_rates.parquet` (domestic rates) | 07 |
| `data_interim/migration_by_year.parquet`     | 07 |
| `data_interim/international_migration_history.parquet` | 07 |
| `data_interim/international_age_pattern.parquet` | 07 |
| `data_interim/special_population.parquet`    | 04 |
| `data_interim/county_agesex.parquet` (age × sex detail) | 03 |
| `data_interim/population_reconciled.parquet` (control totals) | 01 |
| `data_interim/county_components.parquet` (component coverage) | 02 |
| `data_raw/cornell/padprojections115.xls` (benchmark) | Cornell |

Survival is the NCHS NY State 2022 schedule (rebanded to top-code 85)
scaled so each county's implied deaths equal its published deaths of the
last three years (Notebook 07 §2b). ASFR is the county-specific schedule
scaled to launch-year births. Both start the forecast at today's level.

## Migration in two parts

- **Domestic migration** is a rate per person by sex and age, measured
  over the 20 years before the launch year with international migration
  removed (Notebook 07). The engine applies it every year.
- **International migration** is a number of people per year that we
  state directly (§2b): a national level times the county's share of the
  national total. The engine adds those people each year.

## Scenarios

| | Fertility | Domestic migration | International migration (national level) |
|---|---|---|---|
| **baseline** | current | 20-year average | 321,000 a year for ten years, then back to the Census Bureau's 2023 projection over five years |
| **low** | 15% lower | the county's worst five-year stretch of the 20 | none |
| **high** | 15% higher | the county's best five-year stretch of the 20 | the Census Bureau's 2023 projection from the first year |

The domestic shift is additive: we add the difference between the
stretch's average rate and the 20-year average rate to every age's rate.
That moves the level of migration and leaves its age pattern alone. Each
scenario stacks three unfavorable or three favorable assumptions for 25
years, so low and high are outer bounds, not likely outcomes. §5c shows
what each assumption does on its own.

## Output

- `data_interim/county_forecasts.parquet` — one row per (geoid, year,
  sex, age, scenario), launch year through 2050.
- `data_interim/launch_population.parquet` — launch-year age × sex
  population for all 62 NY counties with per-row provenance.
- `data_interim/launch_summary.parquet` — one row per county: launch
  total, status, method, control total, and source vintages.
- `data_interim/launch_components.parquet` — births, deaths, and
  migration per county and year through the launch year, each value
  labeled observed / controlled / estimated.
- `data_interim/launch_component_coverage.parquet` — latest published
  year of each component of change, per county and source.
- `data_interim/international_migration_assumptions.parquet` — net
  international migration per county, year, and scenario, with the
  national level and the county share behind each value.
- `data_interim/county_forecasts_sensitivity.parquet` — county totals by
  year with one assumption changed at a time (§5c).
"""),
    # ---------------------------------------------------------------
    code("""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from popfc.data.census_projections import load_national_nim_projection
from popfc.data.cornell import load_cornell_pad
from popfc.launch import (
    build_launch_population,
    check_launch_foots,
    build_component_history,
    check_component_identities,
    component_coverage,
    latest_published_total_year,
    launch_summary,
    make_engine_ager,
)
from popfc.models.cohort_component import (
    PROJECTION_COLUMNS,
    project_one_county,
)
from popfc.models.international import (
    US_GEOID,
    international_by_age,
    international_from_national,
    international_share,
    national_nim_path,
)
from popfc.models.migration import migration_reference_windows
from popfc.models.mortality import survival_rates_from_life_table
from popfc.paths import DATA_INTERIM, FULL_FIPS, PROJECT_ROOT
from popfc.special_pop import (
    add_special_population,
    special_population_by_age,
    special_population_totals,
    subtract_special_population,
)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)

END_YEAR = 2050
TOP_CODE_AGE = 85
FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"
FIG_DIR.mkdir(exist_ok=True)
WASHINGTON = FULL_FIPS
COHORT = {
    WASHINGTON: "Washington",
    "36091": "Saratoga",
    "36113": "Warren",
    "36083": "Rensselaer",
    "36031": "Essex",
    "36021": "Columbia",
}

# Scenario fertility multipliers (around current observed TFR).
ASFR_LOW = 0.85
ASFR_BASE = 1.00
ASFR_HIGH = 1.15

# Domestic migration scenarios: best and worst stretch of this many years.
REFERENCE_SPAN = 5

# International migration (national level, people per year).
# 321,000: the Census Bureau's projection for July 2025 to June 2026,
# published with Vintage 2025 (press release, January 27, 2026).
INTL_NEAR_TERM_LEVEL = 321_000
INTL_HOLD_YEARS = 10        # forecast years at the near-term level
INTL_RETURN_YEARS = 5       # years to move from there to the long-run level
INTL_SHARE_FIRST_YEAR = 2011  # county share = county sum / US sum, this year through the launch year
"""),
    # ---------------------------------------------------------------
    md("""
## 1. Load inputs
"""),
    code("""
lt = pd.read_parquet(DATA_INTERIM / "life_tables.parquet")
nvsr = lt[lt["source"] == "nchs_nvsr"]
survival_state = survival_rates_from_life_table(nvsr, top_code_age=TOP_CODE_AGE)
survival = pd.read_parquet(DATA_INTERIM / "survival_rates_county.parquet")
mortality_cal = pd.read_parquet(DATA_INTERIM / "mortality_calibration.parquet")
print(f"survival rates rows: {len(survival):,}; one schedule per county ({survival['geoid'].nunique()} counties)")
print("  " + survival.loc[survival["geoid"] == WASHINGTON, "notes"].iloc[0])


# The schedules the forecast used before the deaths calibration.
def previous_survival_geoid(geoid: str) -> str:
    return "36115" if geoid == WASHINGTON else "36000"

asfr_all = pd.read_parquet(DATA_INTERIM / "asfr.parquet")
print(f"asfr rows: {len(asfr_all):,}; latest year: {asfr_all['year'].max()}")

net_mig = pd.read_parquet(DATA_INTERIM / "net_migration_rates.parquet")
print(f"net migration rows: {len(net_mig):,}")
print(f"  basis: {net_mig['year_basis'].iloc[0]}; {net_mig['notes'].iloc[0].split(';')[0]}")
migration_by_year = pd.read_parquet(DATA_INTERIM / "migration_by_year.parquet")
intl_history = pd.read_parquet(DATA_INTERIM / "international_migration_history.parquet")
intl_pattern = pd.read_parquet(DATA_INTERIM / "international_age_pattern.parquet")
intl_history_by_age = international_by_age(
    intl_history[intl_history["geoid"].isin(net_mig["geoid"].unique())], intl_pattern)
print(f"international migration history: {intl_history['year'].min()}-{intl_history['year'].max()}")

agesex = pd.read_parquet(DATA_INTERIM / "county_agesex.parquet")
detail = agesex[(agesex["source"] == "census_sya") & (agesex["kind"] == "estimate")].copy()
pop_reconciled = pd.read_parquet(DATA_INTERIM / "population_reconciled.parquet")
components = pd.read_parquet(DATA_INTERIM / "county_components.parquet")
print(f"age × sex detail: {len(detail):,} rows; counties: {detail['geoid'].nunique()}; "
      f"years {detail['year'].min()}-{detail['year'].max()}; vintage {sorted(detail['vintage'].unique())}")
"""),
    # ---------------------------------------------------------------
    md("""
## 1b. Build the launch population (latest published total, with provenance)

`BASE_YEAR` is not a constant: it is the latest year with a published
county total in `population_reconciled.parquet`. `build_launch_population`
then produces the age × sex population for that year for **all 62 NY
counties**:

- If the Census Bureau's age × sex detail reaches the launch year and
  sums to the published total, we use it unchanged (`observed`).
- If the detail reaches the launch year but sums to a different total,
  we scale it to the published total (`controlled`).
- If the detail stops short of the launch year, the engine ages it
  forward and we scale the result to the published total (`estimated`).
"""),
    code("""
BASE_YEAR = latest_published_total_year(pop_reconciled)
print(f"launch year (latest published county total): {BASE_YEAR}")

ager = make_engine_ager(
    survival, asfr_all, net_mig,
    survival_geoid_for=lambda g: g,
    top_code_age=TOP_CODE_AGE,
    international=intl_history_by_age,
)
launch = build_launch_population(
    detail, pop_reconciled, launch_year=BASE_YEAR, ager=ager, top_code_age=TOP_CODE_AGE,
)
check_launch_foots(launch)
summary = launch_summary(launch)

print(f"launch population: {len(launch):,} rows; counties: {launch['geoid'].nunique()}")
print()
print("Launch status, all 62 counties:")
print(summary.groupby(["value_status", "method", "detail_vintage", "control_vintage"])
      .agg(n_counties=("geoid", "size"),
           min_factor=("control_factor", "min"),
           max_factor=("control_factor", "max"))
      .to_string())
print()
cohort_summary = summary[summary["geoid"].isin(COHORT)].copy()
cohort_summary.insert(1, "county", cohort_summary["geoid"].map(COHORT))
print("Cohort counties — launch provenance:")
print(cohort_summary[["geoid", "county", "year", "population", "value_status", "raw_total",
                      "control_total", "control_factor", "detail_year", "detail_vintage",
                      "control_vintage"]]
      .to_string(index=False, float_format=lambda x: f"{x:,.4f}" if abs(x) < 10 else f"{x:,.0f}"))
print()
print("Washington — how we built the launch population:")
print(" ", summary.loc[summary["geoid"] == WASHINGTON, "notes"].iloc[0])

launch_all = launch[["geoid", "geography", "sex", "age", "population"]].copy()
"""),
    md("""
### 1a. Set the state prison population aside

The engine projects the population *without* state prisoners, and we
add the prison population back at its launch-year level in every
forecast year, with the same age × sex mix. Prisoners do not age in
place, have children in the county, or leave it at the rates residents
do, and Notebook 07 measured migration without them for the same reason.

The assumption this builds in: **each county's state prison population
stays at its launch-year level.** A further closure or a reopening
would move the county total one-for-one.
"""),
    code("""
custody = pd.read_parquet(DATA_INTERIM / "special_population.parquet")
special = special_population_by_age(custody, top_code_age=TOP_CODE_AGE)
special_totals = special_population_totals(special)
assert BASE_YEAR in set(special["year"]), (
    f"no state prison counts for the launch year {BASE_YEAR}; refresh the DOCCS file")
special_launch = special.loc[special["year"] == BASE_YEAR, ["geoid", "sex", "age", "population"]]

base_all = subtract_special_population(
    launch_all.assign(year=BASE_YEAR), special[special["year"] == BASE_YEAR]
).drop(columns="year")

split = pd.DataFrame({
    "launch_total": launch_all.groupby("geoid")["population"].sum().astype(float),
    "state_prison": special_launch.groupby("geoid")["population"].sum(),
    "projected_by_engine": base_all.groupby("geoid")["population"].sum().astype(float),
}).fillna({"state_prison": 0.0})
assert np.allclose(split["launch_total"], split["state_prison"] + split["projected_by_engine"])
show = split.loc[list(COHORT)].copy()
show.insert(0, "county", pd.Series(COHORT))
show["prison_share_pct"] = 100 * show["state_prison"] / show["launch_total"]
print(f"Launch-year ({BASE_YEAR}) population, cohort counties:")
print(show.to_string(float_format=lambda x: f"{x:,.1f}"))

fig, ax = plt.subplots(figsize=(10, 4))
wl_m = launch_all[(launch_all["geoid"] == WASHINGTON) & (launch_all["sex"] == "M")].sort_values("age")
wb_m = base_all[(base_all["geoid"] == WASHINGTON) & (base_all["sex"] == "M")].sort_values("age")
ax.plot(wl_m["age"], wl_m["population"].astype(float), color="C7", label="all men (published)")
ax.plot(wb_m["age"], wb_m["population"].astype(float), color="C0", label="men, without state prisoners")
ax.set_xlabel("age"); ax.set_ylabel("people")
ax.set_title(f"Washington — men by age at launch ({BASE_YEAR}): "
             f"{split.loc[WASHINGTON, 'state_prison']:,.0f} state prisoners set aside")
ax.legend(); ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()
"""),
    code("""
# Diagnostic: scaling factor by county, and Washington's launch pyramid.
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
dev = (summary["control_factor"].astype(float) - 1.0) * 100
axes[0].bar(range(len(summary)), dev.sort_values().to_numpy(), color="C0")
axes[0].axhline(0, color="black", linewidth=0.6)
axes[0].set_xlabel("NY counties, sorted")
axes[0].set_ylabel("control factor − 1 (%)")
axes[0].set_title(f"Scaling applied to reach the published {BASE_YEAR} total")
axes[0].grid(True, alpha=0.3)
if (dev.abs() > 0).any():
    worst = summary.assign(dev=dev.abs()).nlargest(3, "dev")
    axes[0].text(0.02, 0.95,
                 "largest: " + ", ".join(
                     f"{r.geography.replace(' County', '')} {100 * (r.control_factor - 1):+.2f}%"
                     for r in worst.itertuples()),
                 transform=axes[0].transAxes, va="top", fontsize=9)
else:
    axes[0].set_ylim(-1, 1)
    axes[0].text(0.5, 0.75,
                 f"No scaling needed: all {len(summary)} counties are 'observed'.\\n"
                 "The age × sex detail and the county totals come from the same\\n"
                 "Census vintage, so the detail already sums to the total.",
                 transform=axes[0].transAxes, ha="center", va="center", fontsize=10)

wl = launch[launch["geoid"] == WASHINGTON]
status_w = summary.loc[summary["geoid"] == WASHINGTON, "value_status"].iloc[0]
for sex, color, sign in (("M", "C0", -1), ("F", "C1", 1)):
    s = wl[wl["sex"] == sex].sort_values("age")
    axes[1].barh(s["age"], sign * s["population"].astype(float), height=0.9, color=color,
                 alpha=0.7, label=f"launch ({sex})")
    if status_w != "observed":
        axes[1].plot(sign * s["raw_population"].astype(float), s["age"], color="black",
                     linewidth=0.8, label="before scaling" if sex == "M" else None)
axes[1].axvline(0, color="black", linewidth=0.6)
axes[1].set_title(f"Washington {BASE_YEAR} launch pyramid — status: {status_w}")
axes[1].set_xlabel("population"); axes[1].set_ylabel("age (top-coded at 85)")
axes[1].legend(loc="upper right"); axes[1].grid(True, alpha=0.3)
fig.tight_layout()
plt.show()
"""),
    md("""
### Components of change through the launch year

The engine does not consume published births, deaths, or migration for
the launch year directly — it uses rates fitted to history. But the
migration reference windows (§2) and the narrative both rest on the
components for the year ending at the launch date.

`build_component_history` returns births, deaths, and migration for
every county and year through the launch year, each value labeled:

- `observed` — the Census Bureau published it; we use it unchanged.
- `controlled` — population change computed from two published totals.
- `estimated` — the Census Bureau has not published it. We carry last
  year's births and deaths forward and set net migration to population
  change minus natural change, so the components still add up to the
  published totals. International migration is last year's value;
  domestic is the rest.

Notebook 13 tests the `estimated` case against published values. The
coverage table below also shows where the other sources (NYSDOH) stop.
"""),
    code("""
component_history = build_component_history(components, pop_reconciled, launch_year=BASE_YEAR)
check_component_identities(component_history)
at_launch = component_history[component_history["year"] == BASE_YEAR]
assert at_launch.groupby("geoid")["measure"].nunique().eq(at_launch["measure"].nunique()).all()
assert set(launch["geoid"]) <= set(at_launch["geoid"]), "a county lacks launch-year components"
at_launch = at_launch[at_launch["geoid"].isin(launch["geoid"])]

print(f"Components of change at launch year {BASE_YEAR}, all 62 counties — status by measure:")
print(at_launch.groupby(["measure", "value_status", "method"])["geoid"].nunique()
      .rename("n_counties").to_string())
print()
wash_hist = (component_history[(component_history["geoid"] == WASHINGTON)
                               & (component_history["year"] >= BASE_YEAR - 4)]
             .assign(county="Washington"))
print("Washington — components of change, last five years:")
print(wash_hist.pivot_table(index=["geoid", "county", "year"], columns="measure", values="value")
      .round(0).astype(int).to_string())
print()
print(f"Washington — status at {BASE_YEAR}:")
print(wash_hist[wash_hist["year"] == BASE_YEAR][["measure", "value", "value_status", "method",
                                                 "source", "vintage"]].to_string(index=False))
filled_notes = wash_hist[(wash_hist["year"] == BASE_YEAR)
                         & (wash_hist["value_status"] != "observed")]
for _, r in filled_notes.iterrows():
    print(f"  {r['measure']}: {r['notes']}")

coverage = component_coverage(components, BASE_YEAR)
cov_cohort = coverage[coverage["geoid"] == WASHINGTON].copy()
cov_cohort.insert(1, "county", "Washington")
print()
print(f"Washington — latest published year by source (launch year {BASE_YEAR}):")
print(cov_cohort.drop(columns=["geography"]).to_string(index=False))
"""),
    code("""
# Diagnostic: Washington's components over time; hollow markers = filled by us.
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
wh = component_history[(component_history["geoid"] == WASHINGTON)
                       & (component_history["year"] >= 2011)
                       & (component_history["year"] != 2020)]
for ax, measures in zip(axes, [("births", "deaths"),
                               ("net_mig", "domestic_mig", "international_mig")]):
    for i, m in enumerate(measures):
        sub = wh[wh["measure"] == m].sort_values("year")
        ax.plot(sub["year"], sub["value"].astype(float), color=f"C{i}", linewidth=1.2, label=m)
        obs = sub[sub["value_status"] == "observed"]
        fill = sub[sub["value_status"] != "observed"]
        ax.scatter(obs["year"], obs["value"].astype(float), color=f"C{i}", s=18)
        ax.scatter(fill["year"], fill["value"].astype(float), facecolors="white",
                   edgecolors=f"C{i}", s=60, linewidths=1.8, zorder=3)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("year ending July 1 (2020 omitted: April-June only)")
    ax.set_ylabel("persons"); ax.legend(); ax.grid(True, alpha=0.3)
n_filled = int((at_launch["value_status"] != "observed").sum())
axes[0].set_title("Washington — births and deaths")
axes[1].set_title("Washington — migration"
                  + ("  (hollow = estimated by us)" if n_filled else "  (all published)"))
fig.tight_layout()
plt.show()
"""),
    # ---------------------------------------------------------------
    md("""
## 2. Migration assumptions

### 2a. Domestic migration: the 20-year average and its best and worst stretches

Notebook 07 measured domestic migration year by year over the 20-year
window. The baseline uses the 20-year average. The low and high scenarios
move the level to the county's worst and best five-year stretch inside
those 20 years.
"""),
    code("""
ref_periods = migration_reference_windows(
    migration_by_year[migration_by_year["geoid"].isin(COHORT)], span=REFERENCE_SPAN)
household_launch = base_all.groupby("geoid")["population"].sum().astype(float)

display_rows = []
for geoid, name in COHORT.items():
    grp = ref_periods[ref_periods["geoid"] == geoid].set_index("window_kind")
    row = {"geoid": geoid, "county": name}
    for kind in ("baseline", "worst", "best"):
        r = grp.loc[kind]
        row[f"{kind}_years"] = f"{int(r['year_start'])}-{int(r['year_end'])}"
        row[f"{kind}_pct_per_yr"] = 100 * float(r["avg_rate"])
        row[f"{kind}_people_per_yr"] = float(r["avg_rate"]) * household_launch[geoid]
    display_rows.append(row)
ref_display = pd.DataFrame(display_rows)
print("Domestic migration: 20-year average and the worst and best five-year stretches")
print(f"(people per year = rate x {BASE_YEAR} population without state prisoners)")
print(ref_display.to_string(index=False, float_format=lambda x: f"{x:+,.2f}" if abs(x) < 5 else f"{x:+,.0f}"))
"""),
    md("""
### 2b. International migration: a stated national level times the county's share

**National level.** The baseline holds US net international migration at
321,000 a year for ten years. That is the Census Bureau's own projection
for July 2025 to June 2026, made after the 2025 policy changes. It then
returns over five years to the Bureau's 2023 projection (about 0.9
million a year), which predates those changes. Low is no net
international migration. High is the 2023 projection from the first year.

**County share.** Each county's sum of net international migration from
2011 through the launch year, divided by the US sum. The table shows how
much the choice of years matters.
"""),
    code("""
long_run = (load_national_nim_projection().groupby("year")["net_international_migration"]
            .sum().astype(float))
FIRST_YEAR = BASE_YEAR + 1
HOLD_THROUGH = BASE_YEAR + INTL_HOLD_YEARS
RETURN_BY = HOLD_THROUGH + INTL_RETURN_YEARS
INTL_SHARE_YEARS = (INTL_SHARE_FIRST_YEAR, BASE_YEAR)

national_paths = {
    "baseline": national_nim_path(FIRST_YEAR, END_YEAR, hold_level=INTL_NEAR_TERM_LEVEL,
                                  hold_through=HOLD_THROUGH, long_run=long_run, return_by=RETURN_BY),
    "low": national_nim_path(FIRST_YEAR, END_YEAR, hold_level=0.0, hold_through=END_YEAR, long_run=0.0),
    "high": long_run.loc[FIRST_YEAR:END_YEAR].rename("national_nim"),
}
path_notes = {
    "baseline": (f"US level {INTL_NEAR_TERM_LEVEL:,} (Census Bureau projection for the year ending July 1, "
                 f"{FIRST_YEAR}) through {HOLD_THROUGH}; straight line to the Census 2023 projection by {RETURN_BY}"),
    "low": "US level zero in every year",
    "high": "US level from the Census 2023 National Population Projections, main series",
}
print("US net international migration assumed, selected years (thousands):")
print((pd.DataFrame(national_paths).loc[[FIRST_YEAR, HOLD_THROUGH, HOLD_THROUGH + 2, RETURN_BY, END_YEAR]] / 1e3)
      .round(0).astype(int).T.to_string())

shares_all = international_share(intl_history, years=INTL_SHARE_YEARS)
shares = shares_all[shares_all["geoid"].isin(COHORT)]
parts = []
for scen, path in national_paths.items():
    part = international_from_national(shares, path).merge(
        path.rename("national_nim").rename_axis("year").reset_index(), on="year")
    part["scenario"] = scen
    part["notes"] = path_notes[scen]
    parts.append(part)
intl_assumptions = pd.concat(parts, ignore_index=True).merge(
    shares[["geoid", "share", "share_years"]], on="geoid")
intl_assumptions["source"] = "popfc assumption: national level x county share"
intl_assumptions["vintage"] = "census_pep components + census_natproj np2023"
intl_assumptions = intl_assumptions[["geoid", "geography", "year", "scenario", "international_mig",
                                     "national_nim", "share", "share_years", "source", "vintage", "notes"]]
intl_by_age = {scen: international_by_age(intl_assumptions[intl_assumptions["scenario"] == scen], intl_pattern)
               for scen in national_paths}

hist_c = intl_history[intl_history["geoid"].isin(COHORT)]
def hist_mean(y0: int, y1: int) -> pd.Series:
    return hist_c[hist_c["year"].between(y0, y1)].groupby("geoid")["international_mig"].mean()
base_a = intl_assumptions[intl_assumptions["scenario"] == "baseline"].pivot(
    index="geoid", columns="year", values="international_mig")
high_a = intl_assumptions[intl_assumptions["scenario"] == "high"].pivot(
    index="geoid", columns="year", values="international_mig")
tab = pd.DataFrame({
    "county": pd.Series(COHORT),
    "history_2011_2019": hist_mean(2011, 2019),
    f"history_2021_{BASE_YEAR}": hist_mean(2021, BASE_YEAR),
    f"history_{BASE_YEAR}": hist_mean(BASE_YEAR, BASE_YEAR),
    f"baseline_{FIRST_YEAR}_{HOLD_THROUGH}": base_a[FIRST_YEAR],
    f"baseline_{END_YEAR}": base_a[END_YEAR],
    f"high_{FIRST_YEAR}": high_a[FIRST_YEAR],
}).loc[list(COHORT)]
print()
print("Net international migration per year, history and assumption (low is zero):")
print(tab.to_string(float_format=lambda x: f"{x:,.0f}"))

alt_rows = {"county": pd.Series(COHORT)}
for label, yrs in ((f"{INTL_SHARE_YEARS[0]}-{INTL_SHARE_YEARS[1]} (used)", INTL_SHARE_YEARS),
                   ("2011-2019", (2011, 2019)), (f"2021-{BASE_YEAR}", (2021, BASE_YEAR)),
                   (f"{BASE_YEAR} only", (BASE_YEAR, BASE_YEAR))):
    s = international_share(intl_history, years=yrs).set_index("geoid")["share"]
    alt_rows[label] = s.reindex(list(COHORT)) * INTL_NEAR_TERM_LEVEL
print()
print(f"People per year at the {INTL_NEAR_TERM_LEVEL:,} national level, by the years that set the county share:")
print(pd.DataFrame(alt_rows).to_string(float_format=lambda x: f"{x:,.0f}"))
"""),
    code("""
# Diagnostic: history joined to the assumption, US and every cohort county.
scen_colors = {"baseline": "C0", "low": "C3", "high": "C2"}
fig, axes = plt.subplots(2, 4, figsize=(18, 7))
axes = axes.flatten()
panels = [(US_GEOID, "United States (thousands)", 1e3)] + [
    (g, f"{n} County (people)", 1.0) for g, n in COHORT.items()]
for ax, (gid, title, scale) in zip(axes, panels):
    h = intl_history[intl_history["geoid"] == gid].sort_values("year")
    ax.bar(h["year"], h["international_mig"] / scale, color="grey", width=0.8, label="history (Census Bureau)")
    for scen in ("low", "baseline", "high"):
        if gid == US_GEOID:
            y = national_paths[scen] / scale
            ax.plot(y.index, y.values, color=scen_colors[scen], linewidth=1.8, label=f"assumed: {scen}")
        else:
            a = intl_assumptions[(intl_assumptions["geoid"] == gid) & (intl_assumptions["scenario"] == scen)]
            ax.plot(a["year"], a["international_mig"] / scale, color=scen_colors[scen], linewidth=1.8)
    ax.axvline(BASE_YEAR + 0.5, color="black", linewidth=0.6, alpha=0.4)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.3)
handles, labels = axes[0].get_legend_handles_labels()
axes[-1].axis("off")
axes[-1].legend(handles, labels, loc="center", fontsize=10, frameon=False)
fig.suptitle("Net international migration per year — history and the three assumed paths", y=1.0)
fig.tight_layout()
fig.savefig(FIG_DIR / "forecast_international_assumption.png", dpi=150, bbox_inches="tight")
plt.show()

assert (intl_assumptions.loc[intl_assumptions["scenario"] == "low", "international_mig"] == 0).all()
chk = intl_assumptions.pivot_table(index=["geoid", "year"], columns="scenario", values="international_mig")
assert (chk["baseline"] <= chk["high"] + 1e-9).all() and (chk["low"] <= chk["baseline"] + 1e-9).all()
"""),
    # ---------------------------------------------------------------
    md("""
## 3. Run the engine for each cohort county × each scenario

Each scenario combines a fertility multiplier, a shift in the domestic
migration rate (`net_mig_delta`, the stretch's average rate minus the
20-year average rate), and one of the three international paths.
"""),
    code("""
ASFR_YEAR = int(asfr_all.loc[asfr_all["year"] <= BASE_YEAR, "year"].max())
print(f"ASFR schedule year: {ASFR_YEAR} (launch year {BASE_YEAR})")

def _rate_for(ref_df: pd.DataFrame, geoid: str, kind: str) -> float:
    row = ref_df[(ref_df["geoid"] == geoid) & (ref_df["window_kind"] == kind)]
    return float(row["avg_rate"].iloc[0]) if not row.empty else 0.0

results: list[pd.DataFrame] = []
scenario_inputs: list[dict] = []   # for inspection/reporting after the run
for geoid, name in COHORT.items():
    base = base_all[base_all["geoid"] == geoid].copy()
    if base.empty:
        print(f"WARN: no base pop for {geoid} ({name})")
        continue
    # County-specific ASFR for the latest year on or before the launch year
    # (use as forecast schedule, held constant).
    asfr_c = asfr_all[
        (asfr_all["geoid"] == geoid) & (asfr_all["year"] == ASFR_YEAR)
    ][["age", "asfr_per_1000"]].copy()
    if asfr_c.empty:
        print(f"WARN: no ASFR for {geoid} ({name})")
        continue

    cur_rate  = _rate_for(ref_periods, geoid, "baseline")
    best_rate = _rate_for(ref_periods, geoid, "best")
    worst_rate = _rate_for(ref_periods, geoid, "worst")
    # Deltas are the stretch's rate minus the 20-year rate. Baseline = 0 by construction.
    scenarios = {
        "baseline": {"asfr_multiplier": ASFR_BASE, "net_mig_delta": 0.0,
                     "_ref": "baseline"},
        "low":      {"asfr_multiplier": ASFR_LOW,  "net_mig_delta": worst_rate - cur_rate,
                     "_ref": "worst"},
        "high":     {"asfr_multiplier": ASFR_HIGH, "net_mig_delta": best_rate - cur_rate,
                     "_ref": "best"},
    }
    for scenario_name, knobs in scenarios.items():
        ref_kind = knobs.pop("_ref")
        out = project_one_county(
            base, BASE_YEAR, END_YEAR,
            survival=survival, asfr=asfr_c, net_mig=net_mig,
            geoid=geoid, geography=name,
            survival_geoid=geoid,
            net_mig_geoid=geoid,
            top_code_age=TOP_CODE_AGE,
            international=intl_by_age[scenario_name],
            scenario=scenario_name,
            **knobs,
        )
        results.append(out)
        intl_s = intl_assumptions[(intl_assumptions["geoid"] == geoid)
                                  & (intl_assumptions["scenario"] == scenario_name)]
        scenario_inputs.append({
            "geoid": geoid, "geography": name, "scenario": scenario_name,
            "domestic_stretch": ref_kind,
            "asfr_multiplier": knobs["asfr_multiplier"],
            "net_mig_delta": knobs["net_mig_delta"],
            "international_per_yr_first_10": float(
                intl_s.loc[intl_s["year"] <= HOLD_THROUGH, "international_mig"].mean()),
        })

forecasts_household = pd.concat(results, ignore_index=True)
forecasts = add_special_population(forecasts_household, special_launch)[PROJECTION_COLUMNS]
print(f"forecasts rows: {len(forecasts):,}")
print(f"  scenarios: {sorted(forecasts['scenario'].unique())}")
print(f"  year range: {forecasts['year'].min()}-{forecasts['year'].max()}")
print()
print("Per-county scenario inputs:")
print(pd.DataFrame(scenario_inputs)
      .to_string(index=False, float_format=lambda x: f'{x:+.5f}'))
"""),
    # ---------------------------------------------------------------
    md("""
## 4. Total population by year × scenario — Washington
"""),
    code("""
totals = (
    forecasts.groupby(["geoid", "geography", "year", "scenario"])["population"]
    .sum()
    .reset_index()
)

wash = totals[totals["geoid"] == WASHINGTON].copy()
pivot = wash.pivot_table(index="year", columns="scenario", values="population")
print("Washington total population — baseline / low / high:")
print(pivot.round(0).astype(int).to_string())
"""),
    # ---------------------------------------------------------------
    md("""
### Plot all three scenarios with Cornell PAD overlay
"""),
    code("""
pad = load_cornell_pad()["totals"]
pad_wash = pad[pad["geoid"] == WASHINGTON]

# History from the start of the migration window, joined to the forecast,
# so the forecast is read against the years its migration rates come from.
HIST_START_YEAR = 2005   # the first year of the migration window
SPECULATIVE_AFTER = 2035
historical = pd.read_parquet(DATA_INTERIM / "population_reconciled.parquet")
wash_hist = historical[(historical["geoid"] == WASHINGTON)
                       & (historical["year"] >= HIST_START_YEAR)
                       & (historical["year"] <= BASE_YEAR)].sort_values("year")

fig, ax = plt.subplots(figsize=(11, 5))
colors = {"baseline": "C0", "low": "C3", "high": "C2"}
ax.plot(wash_hist["year"], wash_hist["population"],
        color="black", linewidth=1.8, marker="o", markersize=3,
        label=f"Historical (reconciled, {HIST_START_YEAR}-{BASE_YEAR})")
for scen, sub in wash.groupby("scenario"):
    sub = sub.sort_values("year")
    ax.plot(sub["year"], sub["population"], marker="o", markersize=2,
            linewidth=1.4, color=colors[scen], label=f"engine: {scen}")
ax.plot(pad_wash["year"], pad_wash["population"], marker="s", markersize=3,
        linewidth=1.2, color="grey", linestyle="--", label="Cornell PAD (2015-2040)")
ax.axvline(BASE_YEAR, color="black", linewidth=0.6, alpha=0.4)
ax.text(BASE_YEAR + 0.3, ax.get_ylim()[1] * 0.98, "base year",
        ha="left", va="top", fontsize=9, color="black")
# Shade and annotate the post-2035 region where projections are progressively
# more speculative — readers should weight near-term values more.
ax.axvspan(SPECULATIVE_AFTER, 2050, color="grey", alpha=0.06, zorder=0)
ax.axvline(SPECULATIVE_AFTER, color="grey", linestyle=":", linewidth=0.8, alpha=0.7)
ax.text(SPECULATIVE_AFTER + 0.2, ax.get_ylim()[0] + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
        "more speculative beyond 2035",
        ha="left", va="bottom", fontsize=8, color="grey", style="italic")
ax.set_xlabel("year")
ax.set_ylabel("population")
ax.set_title(f"Washington County — history ({HIST_START_YEAR}+) and forecast to 2050 (focus on {BASE_YEAR}-2035)")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "forecast_washington.png", dpi=150, bbox_inches="tight")
plt.show()
"""),
    # ---------------------------------------------------------------
    md("""
### 4b. Cohort time-series small multiples

Same three-scenario fan for each cohort county. Y-axes are
independent so each county's trajectory fills its panel — read this for
*shape* (declining, flat, growing) rather than relative *level*. Cornell
PAD is shown only for Washington in the main projection plot above.
"""),
    code("""
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
hist_cohort = historical[historical["geoid"].isin(COHORT)
                         & (historical["year"] >= HIST_START_YEAR)
                         & (historical["year"] <= BASE_YEAR)]
for ax, (geoid, name) in zip(axes, COHORT.items()):
    hist_sub = hist_cohort[hist_cohort["geoid"] == geoid].sort_values("year")
    ax.plot(hist_sub["year"], hist_sub["population"],
            color="black", linewidth=1.4, label="historical")
    sub = totals[totals["geoid"] == geoid]
    for scen in ["low", "baseline", "high"]:
        s = sub[sub["scenario"] == scen].sort_values("year")
        ax.plot(s["year"], s["population"], color=colors[scen], linewidth=1.4,
                label=scen)
    ax.axvline(BASE_YEAR, color="black", linewidth=0.6, alpha=0.4)
    ax.axvspan(SPECULATIVE_AFTER, 2050, color="grey", alpha=0.06, zorder=0)
    ax.axvline(SPECULATIVE_AFTER, color="grey", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.set_title(f"{name} ({geoid})", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(axis="y", style="plain")
axes[0].legend(loc="best", fontsize=8)
for ax in axes[-3:]:
    ax.set_xlabel("year")
for ax in axes[::3]:
    ax.set_ylabel("population")
fig.suptitle(f"Cohort county forecasts — {BASE_YEAR} base, low / baseline / high scenarios", y=1.00)
fig.tight_layout()
fig.savefig(FIG_DIR / "forecast_cohort_counties.png", dpi=150, bbox_inches="tight")
plt.show()
"""),
    md("""
### 4c. The same six counties, indexed to the launch year

Each county's population divided by its launch-year population, times
100. All six panels share one vertical scale, so this is the chart for
comparing counties: how far each has moved since 2005 and how far each
scenario takes it by 2050.
"""),
    code("""
from matplotlib.ticker import MultipleLocator

base_pop = totals[(totals["scenario"] == "baseline") & (totals["year"] == BASE_YEAR)].set_index("geoid")["population"].astype(float)

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
axes = axes.flatten()
for ax, (geoid, name) in zip(axes, COHORT.items()):
    hist_sub = hist_cohort[hist_cohort["geoid"] == geoid].sort_values("year")
    ax.plot(hist_sub["year"], 100 * hist_sub["population"].astype(float) / base_pop[geoid],
            color="black", linewidth=1.4, label="historical")
    sub = totals[totals["geoid"] == geoid]
    for scen in ["low", "baseline", "high"]:
        s = sub[sub["scenario"] == scen].sort_values("year")
        idx = 100 * s["population"].astype(float) / base_pop[geoid]
        ax.plot(s["year"], idx, color=colors[scen], linewidth=1.4, label=scen)
        ax.annotate(f"{idx.iloc[-1]:.0f}", (END_YEAR, idx.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=colors[scen], va="center",
                    annotation_clip=False)
    ax.axhline(100, color="black", linewidth=0.6, alpha=0.5)
    ax.axvline(BASE_YEAR, color="black", linewidth=0.6, alpha=0.4)
    ax.axvspan(SPECULATIVE_AFTER, 2050, color="grey", alpha=0.06, zorder=0)
    ax.axvline(SPECULATIVE_AFTER, color="grey", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.set_title(f"{name} ({geoid})", fontsize=10)
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", axis="y", alpha=0.55, linewidth=0.6, linestyle=":")
axes[0].legend(loc="lower left", fontsize=8)
for ax in axes[-3:]:
    ax.set_xlabel("year")
for ax in axes[::3]:
    ax.set_ylabel(f"population index ({BASE_YEAR} = 100)")
fig.suptitle(f"Cohort county forecasts indexed to {BASE_YEAR} = 100 — low / baseline / high scenarios", y=1.00)
fig.tight_layout()
fig.savefig(FIG_DIR / "forecast_cohort_counties_indexed.png", dpi=150, bbox_inches="tight")
plt.show()
"""),
    # ---------------------------------------------------------------
    md("""
## 5. Cohort summary — 2050 outcomes
"""),
    code("""
y2050 = totals[totals["year"] == END_YEAR].copy()
y_base = totals[totals["year"] == BASE_YEAR].copy()
joined = y2050.merge(
    y_base.rename(columns={"population": "pop_base"})[["geoid", "scenario", "pop_base"]],
    on=["geoid", "scenario"], how="left",
)
joined["pct_change"] = (
    100.0 * (joined["population"] / joined["pop_base"] - 1.0)
)
print(f"{END_YEAR} populations and % change from {BASE_YEAR}:")
piv = joined.pivot_table(index="geography", columns="scenario", values="population")
piv_pct = joined.pivot_table(index="geography", columns="scenario", values="pct_change")
print()
print(f"{END_YEAR} population:")
print(piv.round(0).astype(int).to_string())
print()
print(f"% change {BASE_YEAR} → {END_YEAR}:")
print(piv_pct.round(1).to_string())
"""),
    # ---------------------------------------------------------------
    md("""
### 5b. 2050 % change ranking

The cohort sorted by baseline % change from the base year, with low/high
scenarios shown as the bracket. Lets you see which counties have the
widest scenario range as well as the central trajectory.
"""),
    code("""
ranking = (joined.pivot_table(index="geography", columns="scenario", values="pct_change")
           .reset_index()
           .sort_values("baseline"))

fig, ax = plt.subplots(figsize=(10, 4.5))
y_pos = np.arange(len(ranking))
ax.barh(y_pos, ranking["baseline"].astype(float),
        color="C0", alpha=0.7, label="baseline", edgecolor="black", linewidth=0.5)
# Error-bar-style bracket for low/high.
for i, row in ranking.reset_index(drop=True).iterrows():
    lo = float(row["low"]); hi = float(row["high"]); base = float(row["baseline"])
    ax.plot([lo, hi], [i, i], color="black", linewidth=1.0)
    ax.plot([lo, lo], [i - 0.15, i + 0.15], color="black", linewidth=1.0)
    ax.plot([hi, hi], [i - 0.15, i + 0.15], color="black", linewidth=1.0)
    ax.scatter([base], [i], color="C0", s=30, zorder=5, edgecolor="black", linewidth=0.5)

ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(ranking["geography"].tolist())
ax.set_xlabel(f"% change {BASE_YEAR} → {END_YEAR}")
ax.set_title(f"Cohort county {BASE_YEAR}→{END_YEAR} population change — baseline (dot) and low/high (bracket)")
ax.grid(True, alpha=0.3, axis="x")
fig.tight_layout()
plt.show()
"""),
    # ---------------------------------------------------------------
    md("""
### 5c. What each assumption does on its own

The low and high scenarios change three things at once. Here we start
from the baseline and change one thing at a time. The first two rows
are earlier methods, for the record: one net rate over five years with
the state's death rates; and the two-part migration method before death
rates were scaled to each county's published deaths.

The row "death rates: one schedule for migration and forecast" measures
migration against today's death rates. Deaths and migration then offset
exactly, and the forecast repeats each cohort's average change over the
window. The baseline differs: it measures migration against the deaths
of the window and forecasts with today's death rates, so a county whose
death rates have moved since the window's average shows that move.
"""),
    code("""
rates_alt = pd.read_parquet(DATA_INTERIM / "net_migration_rates_alternatives.parquet")
held_path = national_nim_path(FIRST_YEAR, END_YEAR, hold_level=INTL_NEAR_TERM_LEVEL,
                              hold_through=END_YEAR, long_run=0.0)
intl_held = international_by_age(international_from_national(shares, held_path), intl_pattern)

def run_variant(geoid: str, name: str, rates: pd.DataFrame, international: pd.DataFrame | None,
                *, previous_survival: bool = False, **knobs) -> pd.Series:
    asfr_c = asfr_all[(asfr_all["geoid"] == geoid) & (asfr_all["year"] == ASFR_YEAR)][["age", "asfr_per_1000"]]
    out = project_one_county(
        base_all[base_all["geoid"] == geoid], BASE_YEAR, END_YEAR,
        survival=(survival_state if previous_survival else survival), asfr=asfr_c, net_mig=rates,
        geoid=geoid, geography=name,
        survival_geoid=(previous_survival_geoid(geoid) if previous_survival else geoid),
        net_mig_geoid=geoid, top_code_age=TOP_CODE_AGE,
        international=international, **knobs,
    )
    return add_special_population(out, special_launch).groupby("year")["population"].sum().astype(float)

BASELINE_LABEL = "baseline"
sens_rows = []
for geoid, name in COHORT.items():
    base_rate = _rate_for(ref_periods, geoid, "baseline")
    variants = {
        "earlier method: 5-year window, international left in, state death rates": (
            rates_alt[rates_alt["variant"] == "previous_window_total"], None, {"previous_survival": True}),
        "earlier method: 20-year domestic rates, state death rates": (
            rates_alt[rates_alt["variant"] == "domestic_state_schedule"], intl_by_age["baseline"],
            {"previous_survival": True}),
        BASELINE_LABEL: (net_mig, intl_by_age["baseline"], {}),
        "death rates: one schedule for migration and forecast": (
            rates_alt[rates_alt["variant"] == "domestic_forecast_schedule"], intl_by_age["baseline"], {}),
        "international left in the migration rates": (
            rates_alt[rates_alt["variant"] == "window_total"], None, {}),
        "international: none": (net_mig, intl_by_age["low"], {}),
        f"international: {INTL_NEAR_TERM_LEVEL:,} US level to {END_YEAR}": (net_mig, intl_held, {}),
        f"international: Census 2023 projection from {FIRST_YEAR}": (net_mig, intl_by_age["high"], {}),
        "domestic: worst five years": (
            net_mig, intl_by_age["baseline"],
            {"net_mig_delta": _rate_for(ref_periods, geoid, "worst") - base_rate}),
        "domestic: best five years": (
            net_mig, intl_by_age["baseline"],
            {"net_mig_delta": _rate_for(ref_periods, geoid, "best") - base_rate}),
        "fertility: 15% lower": (net_mig, intl_by_age["baseline"], {"asfr_multiplier": ASFR_LOW}),
        "fertility: 15% higher": (net_mig, intl_by_age["baseline"], {"asfr_multiplier": ASFR_HIGH}),
    }
    for label, (rates, intl, knobs) in variants.items():
        series = run_variant(geoid, name, rates, intl, **knobs)
        sens_rows.append(pd.DataFrame({"geoid": geoid, "geography": name, "year": series.index,
                                       "variant": label, "population": series.values}))
sensitivity = pd.concat(sens_rows, ignore_index=True)
variant_order = list(variants)

sens_end = sensitivity[sensitivity["year"] == END_YEAR].pivot(
    index="variant", columns="geography", values="population").loc[variant_order, list(COHORT.values())]
print(f"{END_YEAR} population with one assumption changed at a time:")
print(sens_end.round(0).astype(int).to_string())
print()
print(f"Difference from the baseline in {END_YEAR}:")
print((sens_end - sens_end.loc[BASELINE_LABEL]).round(0).astype(int).to_string())

main_base = totals[totals["scenario"] == "baseline"].set_index(["geoid", "year"])["population"].astype(float)
sens_base = sensitivity[sensitivity["variant"] == BASELINE_LABEL].set_index(["geoid", "year"])["population"]
assert np.allclose(sens_base, main_base.reindex(sens_base.index)), "sensitivity baseline differs from the forecast"
"""),
    code("""
w_end = sens_end["Washington"]
diff = (w_end - w_end.loc[BASELINE_LABEL]).drop(BASELINE_LABEL)[::-1]
fig, ax = plt.subplots(figsize=(11.5, 5.4))
bar_colors = ["grey" if k.startswith("earlier method") else ("C3" if v < 0 else "C2") for k, v in diff.items()]
ax.barh(range(len(diff)), diff.values, color=bar_colors, height=0.65)
for i, (k, v) in enumerate(diff.items()):
    ax.text(v + (60 if v >= 0 else -60), i, f"{v:+,.0f}", va="center",
            ha="left" if v >= 0 else "right", fontsize=9)
ax.set_yticks(range(len(diff)))
ax.set_yticklabels(diff.index)
ax.axvline(0, color="black", linewidth=0.8)
pad = 0.18 * (diff.max() - diff.min())
ax.set_xlim(diff.min() - pad, diff.max() + pad)
ax.set_xlabel(f"people, difference from the baseline in {END_YEAR}")
ax.set_title(f"Washington County — {END_YEAR} population with one assumption changed "
             f"(baseline {w_end.loc[BASELINE_LABEL]:,.0f})")
ax.grid(True, alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(FIG_DIR / "forecast_washington_sensitivity.png", dpi=150, bbox_inches="tight")
plt.show()
"""),
    md("""
**Reading the chart.** Grey bars are earlier methods, not assumptions
we vary. For Washington County the choice of migration window and the
level of domestic migration move the 2050 population by thousands. The
international assumption moves it by hundreds, because the county's
international migration is small. In counties with more international
migration (Rensselaer, Saratoga) it matters more.
"""),
    # ---------------------------------------------------------------
    md("""
## 6. Age structure — Washington base-year vs 2050 baseline pyramid
"""),
    code("""
def age_pyramid(forecasts: pd.DataFrame, geoid: str, year: int, scenario: str = "baseline"):
    sub = forecasts[
        (forecasts["geoid"] == geoid)
        & (forecasts["year"] == year)
        & (forecasts["scenario"] == scenario)
    ].copy()
    return sub.pivot_table(index="age", columns="sex", values="population", aggfunc="sum")

p_base = age_pyramid(forecasts, WASHINGTON, BASE_YEAR)
p2050 = age_pyramid(forecasts, WASHINGTON, 2050)

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True, sharex=True)
for ax, (df, year) in zip(axes, [(p_base, BASE_YEAR), (p2050, 2050)]):
    ax.barh(df.index, -df["M"], height=0.85, color="C0", alpha=0.7, label="Male")
    ax.barh(df.index,  df["F"], height=0.85, color="C1", alpha=0.7, label="Female")
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_title(f"Washington — {year} baseline")
    ax.set_xlabel("population")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("age (top-coded 85+)")
axes[0].legend()
fig.tight_layout()
plt.show()
"""),
    # ---------------------------------------------------------------
    md("""
## 7. Components of the Washington decline — natural change vs migration

Decompose the projected population change into births, deaths, and net
migration per forecast year. Each row is the year ending July 1. We
compute births from the ASFR × female-population formula the engine
uses, domestic migration from the migration rates × the population at
the start of the year, international migration from the assumption, and
back out deaths as the residual that makes the identity close:

> **ΔPop = Births − Deaths + NetMig** → **Deaths = Births + NetMig − ΔPop**

This means our three components sum exactly to ΔPop by construction.
We aren't separately tracking deaths in the engine output — the
forecasts parquet stores end-of-year populations by age × sex only, so
deaths-as-residual is the cleanest post-hoc decomposition.
"""),
    code("""
from popfc.models.fertility import REPRO_AGE_MAX, REPRO_AGE_MIN

def decompose_county_scenario(geoid: str, scenario: str = "baseline") -> pd.DataFrame:
    # Births and migration come from the population the engine projects
    # (without state prisoners); totals include the fixed prison population.
    sub = forecasts_household[
        (forecasts_household["geoid"] == geoid) & (forecasts_household["scenario"] == scenario)
    ].copy()
    totals_by_year = forecasts[
        (forecasts["geoid"] == geoid) & (forecasts["scenario"] == scenario)
    ].groupby("year")["population"].sum()
    intl_c = intl_assumptions[
        (intl_assumptions["geoid"] == geoid) & (intl_assumptions["scenario"] == scenario)
    ].set_index("year")["international_mig"].astype(float)

    asfr_c = asfr_all[
        (asfr_all["geoid"] == geoid) & (asfr_all["year"] == ASFR_YEAR)
    ].set_index("age")["asfr_per_1000"].astype(float)

    nm_c = net_mig[net_mig["geoid"] == geoid].copy()
    # Build per-(sex, source_age) m_rate including the open-band boundary.
    closed = nm_c[nm_c["band_type"] == "closed"][["sex", "source_age", "m_rate"]]
    closed = closed.rename(columns={"source_age": "age", "m_rate": "m_rate_closed"})
    boundary = nm_c[nm_c["band_type"] == "boundary"][["sex", "m_rate"]].rename(
        columns={"m_rate": "m_rate_boundary"}
    )

    rows = []
    years = sorted(sub["year"].unique())
    # Flows during t -> t+1 come from the population at t and are labeled t+1.
    for t in years[:-1]:
        gsub = sub[sub["year"] == t]
        # Births: ASFR(age) × Female_Pop(age, t) / 1000, for reproductive ages.
        f_pop = gsub[(gsub["sex"] == "F") & (gsub["age"].between(REPRO_AGE_MIN, REPRO_AGE_MAX))]
        aligned = f_pop.set_index("age")["population"].astype(float).reindex(asfr_c.index).fillna(0)
        births = float((aligned * asfr_c.reindex(aligned.index).fillna(0) / 1000).sum())

        # Migration: sum of (m_rate × source_pop) across closed bands + open-band boundary.
        pop_by_sex_age = gsub[["sex", "age", "population"]].copy()
        pop_by_sex_age["population"] = pop_by_sex_age["population"].astype(float)

        mig_closed = pop_by_sex_age.merge(closed, on=["sex", "age"], how="left")
        mig_closed["mig"] = mig_closed["m_rate_closed"].astype(float).fillna(0) * mig_closed["population"]
        m_closed = float(mig_closed["mig"].sum())

        # Open band: m_boundary applied to P(ω-1) + P(ω). With top-code 85 the open band is age 85.
        TOP = TOP_CODE_AGE
        open_pop = pop_by_sex_age[pop_by_sex_age["age"].isin([TOP - 1, TOP])]
        open_pop_by_sex = open_pop.groupby("sex")["population"].sum().rename("source_pop").reset_index()
        open_merged = open_pop_by_sex.merge(boundary, on="sex", how="left")
        m_open = float((open_merged["source_pop"] * open_merged["m_rate_boundary"].astype(float).fillna(0)).sum())

        domestic = m_closed + m_open
        international = float(intl_c.get(t + 1, 0.0))
        rows.append({"year": t + 1, "total_pop": float(totals_by_year[t + 1]),
                     "delta": float(totals_by_year[t + 1] - totals_by_year[t]),
                     "births": births, "domestic_mig": domestic,
                     "international_mig": international,
                     "net_mig": domestic + international})
    df = pd.DataFrame(rows).set_index("year")
    # Demographic identity: ΔPop = B - D + M  →  D = B + M - ΔPop
    df["deaths"] = df["births"] + df["net_mig"] - df["delta"]
    df["natural_change"] = df["births"] - df["deaths"]
    return df

decomp = decompose_county_scenario(WASHINGTON, "baseline")
print("Washington baseline — decomposition (rounded to whole persons):")
print(decomp[["total_pop", "delta", "births", "deaths", "natural_change", "domestic_mig",
              "international_mig", "net_mig"]]
      .head(15).round(0).astype("Int64").to_string())
print()
total_period = decomp.dropna().agg({
    "births": "sum", "deaths": "sum", "domestic_mig": "sum", "international_mig": "sum",
    "net_mig": "sum", "delta": "sum"
})
print(f"Cumulative {BASE_YEAR+1}→{END_YEAR}:")
print(total_period.round(0).astype("Int64").to_string())
print(f"  identity check (B - D + M − ΔPop): "
      f"{total_period['births'] - total_period['deaths'] + total_period['net_mig'] - total_period['delta']:.3f}")
"""),
    code("""
# Stacked-bar plot: B (+), D (−), NM (+/−), with ΔPop shown as a line.
plot_decomp = decomp.dropna().reset_index()

fig, ax = plt.subplots(figsize=(12, 5))
years = plot_decomp["year"].astype(int).to_numpy()
births = plot_decomp["births"].astype(float).to_numpy()
deaths = plot_decomp["deaths"].astype(float).to_numpy()
net_mig_bars = plot_decomp["net_mig"].astype(float).to_numpy()
delta = plot_decomp["delta"].astype(float).to_numpy()

ax.bar(years, births, color="C2", alpha=0.85, label="Births (+)", edgecolor="black", linewidth=0.3)
ax.bar(years, -deaths, color="C3", alpha=0.85, label="Deaths (−)", edgecolor="black", linewidth=0.3)
# Plot NM stacked on top of (Births - Deaths) so the net is visible.
nat_chg = births - deaths
ax.bar(years, net_mig_bars, bottom=nat_chg, color="C0", alpha=0.85,
       label="Net migration (+/−)", edgecolor="black", linewidth=0.3)
ax.plot(years, delta, color="black", linewidth=1.6, marker="o", markersize=3.5,
        label="ΔPop (annual)", zorder=5)
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xlabel("year (t+1 of the t→t+1 change)")
ax.set_ylabel("persons per year")
ax.set_title(f"Washington baseline — annual decomposition of population change")
ax.grid(True, alpha=0.3, axis="y")
ax.legend(loc="upper right", ncol=2, fontsize=9)
fig.tight_layout()
plt.show()
"""),
    code("""
# Cumulative contribution plot — how much of base→2050 total change came from each component?
cum = plot_decomp[["year"]].copy()
cum["cum_births"] = plot_decomp["births"].cumsum()
cum["cum_deaths"] = -plot_decomp["deaths"].cumsum()
cum["cum_netmig"] = plot_decomp["net_mig"].cumsum()
cum["cum_delta"] = plot_decomp["delta"].cumsum()

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(cum["year"], cum["cum_births"], color="C2", linewidth=1.6, label="Cumulative births (+)")
ax.plot(cum["year"], cum["cum_deaths"], color="C3", linewidth=1.6, label="Cumulative deaths (−, plotted as negative)")
ax.plot(cum["year"], cum["cum_netmig"], color="C0", linewidth=1.6, label="Cumulative net migration")
ax.plot(cum["year"], cum["cum_delta"], color="black", linewidth=2.0, linestyle="--",
        label="Cumulative ΔPop = B − D + NM")
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xlabel("year")
ax.set_ylabel("cumulative persons from base year")
ax.set_title(f"Washington baseline — cumulative contribution of each component, {BASE_YEAR}→{END_YEAR}")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
plt.show()

# Headline summary
final = cum.iloc[-1]
print(f"Cumulative {BASE_YEAR}→{END_YEAR} contributions (baseline, Washington):")
print(f"  Births:        {int(round(final['cum_births'])):>+8,d}")
print(f"  Deaths:        {int(round(final['cum_deaths'])):>+8,d}")
print(f"  Net migration: {int(round(final['cum_netmig'])):>+8,d}")
print(f"  Total ΔPop:    {int(round(final['cum_delta'])):>+8,d}")
print()
if final['cum_delta'] < 0:
    nat = final['cum_births'] + final['cum_deaths']  # cum_deaths is already negative
    mig = final['cum_netmig']
    print(f"Of the {int(round(-final['cum_delta'])):,}-person decline:")
    print(f"  natural change (B − D) contributes: {int(round(nat)):>+8,d}")
    print(f"  net migration contributes:           {int(round(mig)):>+8,d}")
    print(f"    domestic:      {int(round(plot_decomp['domestic_mig'].sum())):>+8,d}")
    print(f"    international: {int(round(plot_decomp['international_mig'].sum())):>+8,d}")
"""),
    md("""
### 7a. Do the forecast's deaths join the published deaths?

The survival schedule is scaled so that implied deaths equal published
deaths over the last three years. The forecast's deaths should therefore
start where the published series ends, and then follow the aging of the
population.
"""),
    code("""
from popfc.data.census import full_year_components

deaths_pub = full_year_components(components[components["source"] == "census_pep"], "deaths")
decomp_all = {g: decompose_county_scenario(g, "baseline") for g in COHORT}
cal_years = mortality_cal.loc[mortality_cal["use"] == "forecast", "calibration_years"].iloc[0]
y0, y1 = (int(v) for v in cal_years.split("-"))

rows = []
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
for ax, (g, name) in zip(axes.ravel(), COHORT.items()):
    d = deaths_pub[deaths_pub["geoid"] == g].sort_values("year")
    f = decomp_all[g]["deaths"]
    ax.bar(d["year"], d["value"], color="0.8", width=0.8, label="published deaths (Census Bureau)")
    ax.plot(f.index, f.values, color="C3", linewidth=1.8, label="forecast deaths, baseline")
    ax.axvline(BASE_YEAR + 0.5, color="black", linewidth=0.6, alpha=0.5)
    ax.set_title(f"{name} County", fontsize=10)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.grid(True, alpha=0.3)
    recent = d.loc[d["year"].between(y0, y1), "value"].mean()
    rows.append({"geoid": g, "county": name,
                 f"published deaths per year, {cal_years}": recent,
                 f"forecast deaths, {BASE_YEAR + 1}": f.loc[BASE_YEAR + 1],
                 "ratio": f.loc[BASE_YEAR + 1] / recent,
                 f"forecast deaths, {END_YEAR}": f.loc[END_YEAR]})
axes[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("Deaths per year — published history and the baseline forecast "
             "(the year ending July 2010 has no published figure)", y=1.0)
fig.tight_layout()
fig.savefig(FIG_DIR / "forecast_deaths_check.png", dpi=150, bbox_inches="tight")
plt.show()

deaths_check = pd.DataFrame(rows).set_index("geoid")
print(deaths_check.to_string(float_format=lambda x: f"{x:,.2f}" if x < 10 else f"{x:,.0f}"))
"""),
    md("""
**Reading the decomposition.** The annual stacked bars show the
three flows for each forecast year, with the black line tracking the
*net* result (ΔPop). The cumulative plot shows how the total
base-year→2050 population change accumulates. For Washington's baseline,
the projected decline comes overwhelmingly from one dominant
direction — either natural change (B − D, negative as deaths exceed
births in an aging county) or net migration, depending on which the
cumulative plot makes obvious. The numeric summary above quantifies it.

Caveat: the engine doesn't separately track deaths; we compute them
as the residual of the demographic identity. That means any
engine-internal numerical drift (rare, but possible at the open-band
boundary) lands in the deaths series. The identity-check value
printed in the previous cell should be very close to zero.
"""),
    # ---------------------------------------------------------------
    md("""
## 8. QA assertions
"""),
    code("""
def qa(forecasts: pd.DataFrame) -> None:
    assert list(forecasts.columns) == PROJECTION_COLUMNS
    # No negative populations.
    assert (forecasts["population"].astype(float) >= 0).all(), "negative population"
    # Base-year totals equal the published county totals.
    published = (
        pop_reconciled[pop_reconciled["year"] == BASE_YEAR]
        .set_index("geoid")["population"].astype(float)
    )
    engine_base = (
        forecasts[(forecasts["year"] == BASE_YEAR) & (forecasts["scenario"] == "baseline")]
        .groupby("geoid")["population"].sum().astype(float)
    )
    miss = (engine_base - published.reindex(engine_base.index)).abs().max()
    assert miss < 1e-6, f"launch-year forecast misses the published total by {miss}"
    base_totals = (
        forecasts[forecasts["year"] == BASE_YEAR]
        .groupby(["geoid", "scenario"])["population"].sum()
    )
    # All scenarios should have the SAME base-year total (input was identical).
    by_county = base_totals.unstack("scenario")
    for col in by_county.columns[1:]:
        diff = (by_county[col] - by_county.iloc[:, 0]).abs().max()
        assert diff < 1e-6, f"scenarios disagree at base year for {col}"
    # All years present.
    expected_years = set(range(BASE_YEAR, END_YEAR + 1))
    actual = set(forecasts["year"].unique())
    assert expected_years == actual, f"missing years: {expected_years - actual}"
    # The state prison population is the same in every year and scenario.
    prison = (forecasts.groupby(["geoid", "scenario", "year"])["population"].sum().astype(float)
              - forecasts_household.groupby(["geoid", "scenario", "year"])["population"].sum().astype(float))
    expected = special_launch.groupby("geoid")["population"].sum().reindex(
        prison.index.get_level_values("geoid")).fillna(0.0).to_numpy()
    assert np.allclose(prison.to_numpy(), expected), "prison population is not constant"
    # Low, baseline, and high are ordered in every county and forecast year.
    by_scen = (forecasts[forecasts["year"] > BASE_YEAR]
               .groupby(["geoid", "year", "scenario"])["population"].sum().astype(float).unstack("scenario"))
    assert (by_scen["low"] < by_scen["baseline"]).all() and (by_scen["baseline"] < by_scen["high"]).all()
    # The engine added exactly the assumed international migrants: the baseline
    # run minus a run with none equals their sum in the first forecast year.
    first = sensitivity[sensitivity["year"] == BASE_YEAR + 1].pivot(
        index="geoid", columns="variant", values="population")
    added = first[BASELINE_LABEL] - first["international: none"]
    assumed = (intl_assumptions[(intl_assumptions["scenario"] == "baseline")
                                & (intl_assumptions["year"] == BASE_YEAR + 1)]
               .set_index("geoid")["international_mig"])
    assert np.allclose(added, assumed.reindex(added.index), atol=1e-6), "international migrants not added in full"
    # The forecast's first-year deaths sit close to recent published deaths.
    assert deaths_check["ratio"].between(0.93, 1.10).all(), deaths_check["ratio"].to_dict()
    print("OK — all QA checks pass.")

qa(forecasts)
"""),
    # ---------------------------------------------------------------
    md("""
## 9. Save
"""),
    code("""
out_path = DATA_INTERIM / "county_forecasts.parquet"
forecasts.to_parquet(out_path, index=False)
print(f"wrote {out_path}  ({len(forecasts):,} rows)")

for name, frame in (("launch_population", launch), ("launch_summary", summary),
                    ("launch_components", component_history),
                    ("launch_component_coverage", coverage)):
    path = DATA_INTERIM / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    print(f"wrote {path}  ({len(frame):,} rows)")

for name, frame in (("international_migration_assumptions", intl_assumptions),
                    ("county_forecasts_sensitivity", sensitivity)):
    path = DATA_INTERIM / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    print(f"wrote {path}  ({len(frame):,} rows)")
"""),
    # ---------------------------------------------------------------
    md("""
## Notes and caveats

- **Domestic migration** is the 20-year average (Notebook 07). The
  back-test (Notebook 14) found 15- and 20-year windows more accurate
  than five years at a 10-year horizon, but the differences between
  windows are modest and the test cannot separate 15 from 20.
- **International migration** is an assumption, not a measurement. No
  period in the data resembles current policy, so the back-test cannot
  check it. The national level, the ten-year hold, and the return to
  the 2023 projection are all choices; §5c shows what they are worth.
- **County international figures** are the Census Bureau's allocation
  of a national estimate, and the county share depends on the years
  used (§2b).
- **State prisoners** are set aside before migration is measured and
  before the engine runs, and added back at their launch-year level
  (§1a). The fertility schedule was scaled on all women, which matters
  only in counties with a women's prison (none of the cohort counties).
- **Mortality** uses the NY State 2022 age pattern scaled so each
  county's implied deaths equal its published deaths of the last three
  years (Notebook 07 §2b), held constant to 2050. No improvement in
  death rates is assumed. The scale moves all ages and both sexes
  together. For Washington the last three years' death rates are about
  7% above the county's 20-year average relative to the same schedule;
  the forecast assumes that level continues (§5c shows what that is
  worth).
- **ASFR** uses the national 2023 age pattern scaled to each county's
  observed base-year total births. The age pattern is held fixed across
  forecast years; only the *level* (via the scaling factor) reflects
  county-specific data. NYSDOH-by-mother's-age data would let us
  refine the county pattern (issue #2).
- **Sex ratio at birth** = 1.05 (fixed).
- **Open band** is 85+. There's no separate handling of internal age
  structure within the open band.

## Next steps

- **Phase 4** — town forecasts for Washington County's 17 MCDs.
  Approach: simpler statistical models (ARIMA/ETS) on town totals,
  constrained to sum to the county forecast.
- **County 2026 international migration** arrives with Vintage 2026
  (spring 2027) and is the first full year under the 2025 policies;
  revisit the near-term level then.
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
