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
# 07 — Net Migration (Phase 3 prep)

**Goal.** Estimate per-age, per-sex net migration rates for every NY
county, by the **residual method**. Rates are expressed per source-age
person so the cohort-component engine can apply them additively to
survival.

## Method

For each county-year pair (t, t+1) and each (sex, age):

    M(x+1, t+1) = P_obs(x+1, t+1) − P(x, t) × S(x)    (closed)
    M(ω,   t+1) = P_obs(ω,   t+1) − (P(ω-1, t) + P(ω, t)) × S_b    (open)

    m(x → x+1) = M(x+1, t+1) / P(x, t)                (closed)
    m_boundary = M(ω, t+1) / (P(ω-1, t) + P(ω, t))    (open)

Survival rates: NCHS NY State 2022 single-year period life table,
rebanded to top-code 85 (matching Census SYA / CDC top-code). Applied
uniformly to all NY counties (no county-specific mortality refinement
in v1; that's Phase-4 USALEEP territory if needed).

Year-pairs available: every consecutive pair of July-1 estimates in the
Census SYA file (2020-21 through 2024-25 = 5 pairs under Vintage 2025).
We average the rates across all pairs to reduce noise.

## Caveat

Single-year, single-age county-level residuals are noisy. With only a
handful of year-pairs, the smoothing is mild. The engine consuming these
should expect outlier rates and can layer additional smoothing or
capping if instability shows up in long-horizon projections.

## Output

`data_interim/net_migration_rates.parquet` — one row per (geoid, sex,
age), with averaged `m_rate` and a `year_basis` description of which
year-pairs contributed.
"""),
    # ---------------------------------------------------------------
    code("""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from popfc.models.migration import (
    NET_MIGRATION_RATES_COLUMNS,
    build_net_migration_rates,
)
from popfc.models.mortality import survival_rates_from_life_table
from popfc.paths import DATA_INTERIM, FULL_FIPS
from popfc.special_pop import (
    adjust_components_for_special_population,
    special_population_by_age,
    special_population_totals,
    subtract_special_population,
)

pd.set_option("display.width", 160)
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
# Component years that do not span a full year (April 1 to July 1, 2020).
STUB_YEARS = (2020,)
"""),
    # ---------------------------------------------------------------
    md("""
## 1. Load population data and rebanded survival rates
"""),
    code("""
agesex = pd.read_parquet(DATA_INTERIM / "county_agesex.parquet")
# Census SYA July-1 estimates (all 62 NY counties, 2020-latest).
pop = agesex[
    (agesex["source"] == "census_sya")
    & (agesex["kind"] == "estimate")
].copy()
print(f"pop rows: {len(pop):,}  ({pop['geoid'].nunique()} counties × "
      f"{pop['year'].nunique()} years × {pop['age'].nunique()} ages × {pop['sex'].nunique()} sexes)")

# Measure migration on the population without state prisoners (Notebook 04 §7b).
custody = pd.read_parquet(DATA_INTERIM / "special_population.parquet")
special = special_population_by_age(custody, top_code_age=TOP_CODE_AGE)
special_totals = special_population_totals(special)
pop_total = pop
pop = subtract_special_population(pop_total, special[special["year"].isin(pop_total["year"].unique())])
removed = (pop_total.groupby(["geoid", "year"])["population"].sum().astype(float)
           - pop.groupby(["geoid", "year"])["population"].sum().astype(float))
print(f"state prison population removed: {removed[removed > 0].index.get_level_values('geoid').nunique()} "
      f"counties; Washington by year: "
      + ", ".join(f"{y}: {v:,.0f}" for y, v in removed.loc[WASHINGTON].items()))

lt = pd.read_parquet(DATA_INTERIM / "life_tables.parquet")
nvsr = lt[lt["source"] == "nchs_nvsr"]
survival = survival_rates_from_life_table(nvsr, top_code_age=TOP_CODE_AGE)
print(f"survival rates (top-coded at {TOP_CODE_AGE}): {len(survival):,} rows")
print(survival.groupby("band_type").size().to_string())
"""),
    # ---------------------------------------------------------------
    md("""
## 2. Build net migration rates (statewide, averaged across all year-pairs)
"""),
    code("""
m = build_net_migration_rates(
    pop, survival,
    top_code_age=TOP_CODE_AGE,
    state_geoid="36000",
)
prison_counties = set(special_totals.loc[special_totals["population"] > 0, "geoid"])
m["notes"] = m["notes"].where(
    ~m["geoid"].isin(prison_counties),
    "household basis: state prison population (NYS DOCCS) removed before measuring migration",
)
# Same method on the total population, for the comparison in section 2b only.
m_total_basis = build_net_migration_rates(
    pop_total, survival, top_code_age=TOP_CODE_AGE, state_geoid="36000",
)
print(f"net_migration_rates rows: {len(m):,}  "
      f"({m['geoid'].nunique()} counties × {m['sex'].nunique()} sexes × "
      f"{m['age'].nunique()} ages)")
print()
# Distribution
print("m_rate summary (all county-sex-age cells):")
print(m["m_rate"].astype(float).describe().to_string())
print()
# Year basis (the same string everywhere: every county has the same pairs)
print("year_basis sample:", m["year_basis"].iloc[0])
"""),
    # ---------------------------------------------------------------
    md("""
## 2b. What removing the prison population changes

A prison that shrinks or closes looks like out-migration to the
residual method. Great Meadow Correctional Facility in Washington
County emptied between 2022 and late 2024, and the county's state
prison population fell from 2,156 to 640. Measured on the total
population, that reads as about 300 men leaving every year, and the
forecast would repeat it every year to 2050.

The table applies each set of rates to the latest population to show
the net migrants per year each one implies. Counties without a state
prison are unchanged.
"""),
    code("""
latest_year = int(pop["year"].max())

def implied_migrants(rates: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    src = (base[base["year"] == latest_year].groupby(["geoid", "sex", "age"])["population"].sum()
           .astype(float).rename("source_pop").reset_index().rename(columns={"age": "source_age"}))
    closed = rates[rates["band_type"] == "closed"].merge(src, on=["geoid", "sex", "source_age"], how="left")
    closed["migrants"] = closed["m_rate"].astype(float) * closed["source_pop"]
    top = base[(base["year"] == latest_year) & (base["age"] >= TOP_CODE_AGE - 1)]
    top = top.groupby(["geoid", "sex"])["population"].sum().astype(float).rename("source_pop").reset_index()
    boundary = rates[rates["band_type"] == "boundary"].merge(top, on=["geoid", "sex"], how="left")
    boundary["migrants"] = boundary["m_rate"].astype(float) * boundary["source_pop"]
    return pd.concat([closed, boundary], ignore_index=True)

before = implied_migrants(m_total_basis, pop_total)
after = implied_migrants(m, pop)
first_year = int(pop["year"].min())
prison_wide = (special_totals.pivot(index="geoid", columns="year", values="population")
               .reindex(columns=[first_year, latest_year]).fillna(0.0))
prison_change = (prison_wide[latest_year] - prison_wide[first_year]) / (latest_year - first_year)
cmp_rows = []
for g, name in COHORT.items():
    row = {"geoid": g, "county": name, "prison_change_per_yr": float(prison_change.get(g, 0.0))}
    for label, frame in (("total_basis", before), ("household_basis", after)):
        f = frame[frame["geoid"] == g]
        for sex in ("M", "F"):
            row[f"{label}_{sex}"] = f.loc[f["sex"] == sex, "migrants"].sum()
    cmp_rows.append(row)
basis_cmp = pd.DataFrame(cmp_rows)
print(f"Implied net migrants per year (rates × {latest_year} population):")
print(basis_cmp.to_string(index=False, float_format=lambda x: f"{x:+,.0f}"))

fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
for ax, sex in zip(axes[:2], ("M", "F")):
    for frame, color, label in ((before, "C7", "total population"), (after, "C0", "without state prisoners")):
        f = frame[(frame["geoid"] == WASHINGTON) & (frame["sex"] == sex)
                  & (frame["band_type"] == "closed")].sort_values("age")
        smooth = f["migrants"].rolling(5, center=True, min_periods=1).mean()
        ax.plot(f["age"], smooth, color=color, linewidth=1.6, label=label)
    ax.axhline(0, color="grey", linewidth=0.6)
    ax.set_title(f"Washington — implied net migrants per year by age, {'men' if sex == 'M' else 'women'}")
    ax.set_xlabel("destination age (5-year centered mean)")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("people per year"); axes[0].legend()
x = np.arange(len(basis_cmp)); width = 0.2
for i, (col, color, label) in enumerate([
        ("total_basis_M", "C7", "men, total population"), ("household_basis_M", "C0", "men, without prisoners"),
        ("total_basis_F", "#cccccc", "women, total population"), ("household_basis_F", "C1", "women, without prisoners")]):
    axes[2].bar(x + (i - 1.5) * width, basis_cmp[col], width, color=color, label=label)
axes[2].axhline(0, color="black", linewidth=0.6)
axes[2].set_xticks(x); axes[2].set_xticklabels(basis_cmp["county"])
axes[2].set_title("Implied net migrants per year, cohort counties")
axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3, axis="y")
fig.tight_layout()
plt.show()

w = basis_cmp.set_index("geoid").loc[WASHINGTON]
no_prison = basis_cmp[~basis_cmp["geoid"].isin(prison_wide[(prison_wide > 0).any(axis=1)].index)]
assert np.allclose(no_prison["total_basis_M"], no_prison["household_basis_M"])
assert abs(w["household_basis_M"] - w["household_basis_F"]) < abs(w["total_basis_M"] - w["total_basis_F"]), (
    "removing prisoners should narrow Washington's gap between men's and women's migration")
"""),
    md("""
## 3. Washington — migration profile by age, by sex

### How we compute these rates (recap)

We don't observe migration directly — we infer it as the **residual**
between observed population change and expected survival. For each
(county, sex, single year of age, year-pair t → t+1):

1. Census SYA gives us `P(x, t)` — the July 1 population at age x in
   year t.
2. The NCHS NY State 2022 single-year period life table gives us
   `S(x)` — the probability that a person aged x survives one year to
   age x+1. We apply the same life table to all 62 NY counties; the
   project deliberately doesn't refine mortality by county. So any
   county-level difference between observed and expected population
   shows up here as migration, not as a county-specific mortality
   effect.
3. The expected age-(x+1) population at t+1 if nobody moved is just
   `P(x, t) × S(x)`.
4. Census SYA also gives us the *actually observed* age-(x+1)
   population at t+1: `P_obs(x+1, t+1)`.

We take the difference and call it net migration:

> **M(x+1, t+1) = P_obs(x+1, t+1) − P(x, t) × S(x)**

We then convert to a rate per source-age person:

> **m(x → x+1) = M(x+1, t+1) / P(x, t)**

Positive values mean net in-migration into age x+1 from outside the
county; negative values mean net out-migration. Census SYA gives us
one year-pair per consecutive pair of July-1 estimates (2020→21 through
2024→25 under Vintage 2025); we average rates across all pairs to
reduce noise. The averaged rate is what the
cohort-component engine in notebook 08 applies year by year.

### Reading the plot

Net migration rates by single year of age are noisy at the county
level, especially in small rural counties where a few movers can shift
the rate visibly. Below we plot raw rates and a centered 5-year
rolling mean for readability.
"""),
    code("""
def plot_county(m: pd.DataFrame, geoid: str, name: str):
    wash = m[(m["geoid"] == geoid) & (m["band_type"] == "closed")].copy()
    wash = wash.sort_values(["sex", "age"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    for ax, sex in zip(axes, ["M", "F"]):
        sub = wash[wash["sex"] == sex].sort_values("age")
        ages = sub["age"].to_numpy()
        rates = sub["m_rate"].astype(float).to_numpy()
        smooth = pd.Series(rates).rolling(5, center=True, min_periods=1).mean().to_numpy()
        ax.plot(ages, rates, color="C0", alpha=0.4, linewidth=0.8, label="raw")
        ax.plot(ages, smooth, color="C0", linewidth=1.6, label="5-yr centered mean")
        ax.axhline(0, color="grey", linewidth=0.6)
        ax.set_title(f"{name} ({geoid}) — {sex}")
        ax.set_xlabel("destination age")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("net migration rate per source-age person")
    axes[0].legend()
    fig.suptitle("Net migration rates by age, by sex (3-yr avg)", y=1.02)
    fig.tight_layout()
    plt.show()

plot_county(m, WASHINGTON, "Washington")
"""),
    # ---------------------------------------------------------------
    md("""
## 4. Cohort summary — total net migration rate by county
"""),
    code("""
# County total: average across all ages and sexes, weighted by source-age pop
# (2022, the middle year; household basis).
pop_2022 = pop[pop["year"] == 2022].copy()
pop_2022_by_age = pop_2022.groupby(["geoid", "sex", "age"])["population"].sum().rename("source_pop")

m_with_pop = m.merge(
    pop_2022_by_age.reset_index().rename(columns={"age": "source_age"}),
    on=["geoid", "sex", "source_age"], how="left",
)
# Aggregate to county total: sum(m_rate * source_pop) / sum(source_pop)
county_total = (
    m_with_pop.assign(weighted=lambda d: d["m_rate"].astype(float) * d["source_pop"].astype(float))
    .groupby("geoid")
    .agg(
        geography=("geography", "first"),
        weighted_sum=("weighted", "sum"),
        pop_sum=("source_pop", "sum"),
    )
)
county_total["overall_m_rate"] = county_total["weighted_sum"] / county_total["pop_sum"]
county_total["overall_m_rate_pct"] = county_total["overall_m_rate"] * 100

print("Cohort county net migration rate (per year, all ages):")
sub = county_total.loc[list(COHORT)].copy()
sub["county"] = pd.Series(COHORT)
print(sub[["county", "overall_m_rate_pct"]]
      .to_string(float_format=lambda x: f'{x:+.3f}%'))
print()
print("All 62 NY counties — overall net migration rate distribution:")
print(county_total["overall_m_rate_pct"].describe().to_string())
"""),
    # ---------------------------------------------------------------
    md("""
## 4b. Outlier audit — implausibly large per-cohort migration rates

The residual method is noisy when populations are small or when
year-over-year measurement is rough. A migration rate of `m_rate = 0.20`
means 20% of that (source age, sex) cohort moved (net) in one year —
implausibly high in most circumstances. We flag any (county, sex, age)
cohort with `|m_rate| > 0.20` and look at where they cluster.

Two questions matter:
- **Cohort counties**: do the rates look stable? If Washington has many
  flagged cells, we should be skeptical of its forecast.
- **Distribution**: is the long tail concentrated in a few counties
  (small counties where noise dominates) or spread across the state?
"""),
    code("""
M_RATE_THRESH = 0.20

m_rate_outliers = m[m["m_rate"].abs() > M_RATE_THRESH].copy()
total_cells = m["m_rate"].notna().sum()
print(f"Per-cohort net migration rate audit:")
print(f"  Total (county, sex, age) cells with rate: {total_cells:>5,}")
print(f"  Flagged (|m_rate| > {M_RATE_THRESH:.0%}):     {len(m_rate_outliers):>5,}  "
      f"({100*len(m_rate_outliers)/total_cells:.1f}%)")
print()
print(f"Top counties by # of flagged cells:")
print(m_rate_outliers.groupby("geography").size()
                    .sort_values(ascending=False).head(15)
                    .to_string())

# Cohort-specific count.
cohort_flagged = m_rate_outliers[m_rate_outliers["geoid"].isin(COHORT)]
print()
print(f"Flagged cells per cohort county (out of 170 total = 2 sex x 85 ages):")
for g, name in COHORT.items():
    count = (cohort_flagged["geoid"] == g).sum()
    print(f"  {name:<12} ({g}): {count:>3}")
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# Distribution of m_rate (clip to readable range).
all_rates = m["m_rate"].astype(float).dropna()
axes[0].hist(all_rates.clip(-0.5, 0.5), bins=60, color="C0", alpha=0.8)
axes[0].axvline(0, color="black", linewidth=0.6)
axes[0].axvline(M_RATE_THRESH, color="C3", linewidth=1.0, linestyle="--",
                label=f"flag |m_rate| > {M_RATE_THRESH:.0%}")
axes[0].axvline(-M_RATE_THRESH, color="C3", linewidth=1.0, linestyle="--")
axes[0].set_xlabel("net migration rate (per source-age person per year)")
axes[0].set_ylabel("# (county, sex, age) cells")
axes[0].set_title("Distribution of per-cohort net migration rates (all 62 NY counties)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Where in the age range do flagged cells concentrate?
by_age = m_rate_outliers.groupby("source_age").size()
axes[1].bar(by_age.index, by_age.values, color="C3", alpha=0.7)
axes[1].set_xlabel("source age")
axes[1].set_ylabel("# flagged cells across all counties")
axes[1].set_title(f"Where flagged rates land by age (|m_rate| > {M_RATE_THRESH:.0%})")
axes[1].grid(True, alpha=0.3, axis="y")
fig.tight_layout()
plt.show()
"""),
    md("""
**What this shows.** Most county-sex-age cells sit within ±5% (a
moderate migration rate); the long tail beyond ±20% concentrates in
a few small counties where year-over-year noise in single-age
populations dominates. Flagged cells cluster at young-adult ages
(college / early-career mobility) and at the oldest ages (small
populations + measurement noise). The CCM engine smooths some of
this via the 4 year-pair averaging in `build_net_migration_rates`,
but per-cohort rates still inherit the volatility.

For the cohort counties, the flag count tells you which county's
forecast inputs are *most affected by small-sample noise*. A high
number here doesn't mean the forecast is wrong — it means the
underlying migration signal is weaker and the projection will be
more sensitive to the averaging window.
"""),
    # ---------------------------------------------------------------
    md("""
## 5. QA assertions
"""),
    code("""
def qa(m: pd.DataFrame) -> None:
    assert list(m.columns) == NET_MIGRATION_RATES_COLUMNS
    # All 62 NY counties present, both sexes.
    assert m["geoid"].nunique() == 62
    assert set(m["sex"].unique()) == {"M", "F"}
    # Per-county-sex shape: 84 closed (ages 1-84) + 1 boundary (85)
    by_slice = m.groupby(["geoid", "sex"]).size()
    assert (by_slice == 85).all()
    # m_rate must be finite (NaN means projection couldn't be computed)
    nan_count = int(m["m_rate"].isna().sum())
    if nan_count:
        print(f"WARNING: {nan_count} NaN rates (county-sex-age cells lacking a year-pair)")
    print("OK — schema and shape checks pass.")

qa(m)
"""),
    # ---------------------------------------------------------------
    md("""
## 6. Save
"""),
    code("""
out_path = DATA_INTERIM / "net_migration_rates.parquet"
m.to_parquet(out_path, index=False)
print(f"wrote {out_path}  ({len(m):,} rows)")
"""),
    # ---------------------------------------------------------------
    md("""
## 7. Decomposition — domestic vs international migration (Batch 4b)

The residual method gives us *net* migration rates per cell. PEP V2025
publishes county-level **domestic and international migration counts**
separately. By combining those PEP-level shares with an age-shape
adjustment derived from ACS B07001 (Geographical Mobility by Age), we
can split each cell's `m_total` into a `m_dom` and `m_int` component
while preserving baseline forecast invariance (`m_dom + m_int =
m_total` per cell).

### Why this matters

Same-shape, same-level migration projections collapse two demographic
processes that respond very differently to policy and economic
conditions. The 2020-2025 PEP record for Washington County is the
clearest example:

- **domestic** swings from -630 to +161 (volatile, driven by housing,
  jobs, retirement migration)
- **international** is steady at 0 to +162 (immigration policy,
  family reunification, refugee placement — slow-moving aggregates)

When net is small (e.g., +6 for Essex County) but components are large
(-26 dom + +32 int), the *signed* domestic factor `p_dom_county`
falls outside [0, 1] — those counties are flagged so downstream
scenario users understand that component multipliers can produce
disproportionate net swings there.

### Inputs

- `net_migration_rates.parquet` (built above) — m_total per cell
- `county_components.parquet` — PEP `domestic_mig` + `international_mig`
- ACS B07001, latest 5-year release on disk (`LATEST_ACS5_YEAR`) —
  age × mobility-origin (via `popfc.data.acs.load_acs5_group`)
"""),
    code("""
from popfc.data.acs import LATEST_ACS5_YEAR, load_acs5_group, GEO_COUNTY
from popfc.models.migration import (
    b07001_age_component_shape,
    expand_age_shape_to_single_year,
    decompose_net_migration,
    NET_MIGRATION_COMPONENTS_COLUMNS,
)

# Load PEP components (statewide, all years 2010-2025).
components_published = pd.read_parquet(DATA_INTERIM / "county_components.parquet")
# Household basis: a fall in the prison population is not domestic out-migration.
components = adjust_components_for_special_population(
    components_published, special_totals, skip_years=STUB_YEARS)
print(f"components rows: {len(components):,}; "
      f"measures: {sorted(components['measure'].unique())}")
wd = (pd.concat({"published": components_published, "household_basis": components})
      .reset_index(level=0, names="basis"))
wd = wd[(wd["geoid"] == WASHINGTON) & (wd["measure"] == "domestic_mig") & (wd["year"] >= 2019)
        & (wd["source"] == "census_pep")].sort_values("vintage").drop_duplicates(["basis", "year"], keep="last")
print()
print("Washington — net domestic migration, published and with the prison change removed:")
print(wd.pivot(index="year", columns="basis", values="value")[["published", "household_basis"]]
      .astype(float).to_string(float_format=lambda x: f"{x:+,.0f}"))

# Pull / read-from-cache ACS B07001 for all NY counties, latest 5-year release.
b07001 = load_acs5_group(
    "B07001", year=LATEST_ACS5_YEAR, geography=GEO_COUNTY, state_fips="36",
)
print(f"B07001 (ACS 5-year {LATEST_ACS5_YEAR - 4}-{LATEST_ACS5_YEAR}) rows: {len(b07001):,}, "
      f"counties: {b07001['geoid'].nunique()}")
"""),
    md("""
### 7a. Age × mobility-origin shape (NY state-aggregate)

`f_dom(age)` is the fraction of (domestic + international) inflows at
each age band that came from domestic origins (different county in
same state, plus different state). Intra-county moves are excluded —
they don't affect county-level net migration. Same-house non-movers
are excluded — they're not migrants.
"""),
    code("""
shape_band = b07001_age_component_shape(b07001, state_filter="36")
shape_single = expand_age_shape_to_single_year(shape_band, top_code_age=TOP_CODE_AGE)

print(f"f_dom by age band (NY state-aggregate, B07001 {LATEST_ACS5_YEAR - 4}-{LATEST_ACS5_YEAR}):")
print(shape_band[["age_band", "domestic", "international", "f_dom"]]
      .to_string(index=False, float_format=lambda x: f'{x:,.0f}' if x > 10 else f'{x:.4f}'))

# Plot the age-shape: f_dom vs age band
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
band_x = shape_band["age_lower"].astype(float).to_numpy()
band_f = shape_band["f_dom"].astype(float).to_numpy()
band_labels = shape_band["age_band"].tolist()

axes[0].plot(band_x, band_f, marker="o", color="C0")
overall = float(band_f.mean())
axes[0].axhline(overall, color="grey", linewidth=0.8, linestyle="--",
                label=f"unweighted mean ({overall:.3f})")
axes[0].set_xlabel("age (band lower bound)")
axes[0].set_ylabel("f_dom = domestic / (domestic + international)")
axes[0].set_title("NY state age-shape: domestic share of dom+int inflows (B07001)")
axes[0].grid(True, alpha=0.3)
axes[0].legend()
axes[0].set_ylim(0.75, 0.95)

# Absolute volumes by component
axes[1].plot(band_x, shape_band["domestic"].astype(float), marker="o",
             color="C0", label="domestic inflows")
axes[1].plot(band_x, shape_band["international"].astype(float), marker="o",
             color="C3", label="international inflows")
axes[1].set_xlabel("age (band lower bound)")
axes[1].set_ylabel("# inflows over 5 years (NY state)")
axes[1].set_title("Absolute inflow volume by component")
axes[1].set_yscale("log")
axes[1].grid(True, alpha=0.3, which="both")
axes[1].legend()

fig.tight_layout()
plt.show()
"""),
    md("""
### 7b. County-level domestic share (`p_dom_county`)

`p_dom_county = sum(domestic_mig) / (sum(domestic_mig) + sum(international_mig))`
over the six most recent PEP component years (`SHARE_YEARS`, ending at
the latest published year). It's a *signed* factor — counties where one
component is negative and the other positive will have `p_dom_county`
outside `[0, 1]`. That's not a probability — it's the cell-level
multiplier the engine applies when splitting `m_total` into components.
Counties with `|p_dom_county| > 5` are flagged unstable because their
net is small relative to their offsetting components.
"""),
    code("""
pep_mig = components[
    (components["source"] == "census_pep") & (components["measure"] == "domestic_mig")
    & components["value"].notna()
]
LATEST_COMPONENT_YEAR = int(pep_mig["year"].max())
SHARE_YEARS = (LATEST_COMPONENT_YEAR - 5, LATEST_COMPONENT_YEAR)
print(f"domestic/international share window: PEP component years {SHARE_YEARS[0]}-{SHARE_YEARS[1]}")
decomp = decompose_net_migration(
    net_mig=m,
    pep_components=components,
    age_shape_single_year=shape_single,
    share_years=SHARE_YEARS,
)
print(f"decomp rows: {len(decomp):,}, cols: {list(decomp.columns)}")

# Per-county p_dom — one row per county (all cells share the value).
per_county = decomp.drop_duplicates("geoid")[
    ["geoid", "geography", "p_dom_county", "notes"]
].copy()
per_county["p_dom_county"] = per_county["p_dom_county"].astype(float)
per_county = per_county.sort_values("p_dom_county")

print()
print("Cohort counties — p_dom_county:")
cohort_df = per_county[per_county["geoid"].isin(COHORT)].copy()
cohort_df["name"] = cohort_df["geoid"].map(COHORT)
print(cohort_df[["name", "geoid", "p_dom_county", "notes"]].to_string(index=False,
      float_format=lambda x: f'{x:+.3f}'))

print()
flagged = per_county[per_county["notes"].str.startswith("p_dom_unstable")][
    ["geoid", "geography", "p_dom_county"]
]
print(f"Counties flagged unstable (|p_dom_county| > 5): {len(flagged)}")
print(flagged.to_string(index=False, float_format=lambda x: f'{x:+.2f}'))
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
# All 62 counties as a strip
axes[0].axhline(0, color="grey", linewidth=0.6)
axes[0].axhline(1, color="grey", linewidth=0.6)
ys = per_county["p_dom_county"].astype(float).to_numpy()
xs = range(len(ys))
colors = ["C3" if per_county.iloc[i]["notes"].startswith("p_dom_unstable") else "C0"
          for i in range(len(ys))]
axes[0].scatter(xs, ys, c=colors, s=24, alpha=0.8)
axes[0].set_xlabel("county rank (sorted by p_dom_county)")
axes[0].set_ylabel("p_dom_county")
axes[0].set_title("Per-county domestic share (red = unstable, |p_dom| > 5)")
axes[0].grid(True, alpha=0.3)

# Histogram clipped
axes[1].hist(ys.clip(-5, 5), bins=40, color="C0", alpha=0.7)
axes[1].axvline(0, color="grey", linewidth=0.6)
axes[1].axvline(1, color="grey", linewidth=0.6, linestyle="--",
                label="p_dom = 1 (purely domestic-driven net)")
axes[1].set_xlabel("p_dom_county (clipped to [-5, 5] for readability)")
axes[1].set_ylabel("# counties")
axes[1].set_title("Distribution of p_dom_county across 62 NY counties")
axes[1].grid(True, alpha=0.3)
axes[1].legend()
fig.tight_layout()
plt.show()
"""),
    md("""
### 7c. Decomposed migration rates by age — Washington

Each line below shows m_dom (blue) and m_int (red) by age, with their
sum equal to the original m_total (grey dashed). For Washington
(p_dom = +1.60), m_dom and m_int have **opposite signs** at every
age — net domestic out-migration mostly offsets net international
in-migration. A scenario that reduces international flows (e.g., a
tighter immigration policy) would amplify Washington's net population
loss.
"""),
    code("""
def plot_decomp(decomp: pd.DataFrame, geoid: str, name: str):
    sub = decomp[(decomp["geoid"] == geoid) & (decomp["band_type"] == "closed")].copy()
    sub = sub.sort_values(["sex", "age"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    for ax, sex in zip(axes, ("M", "F")):
        s = sub[sub["sex"] == sex].sort_values("age")
        ages = s["age"].to_numpy()
        m_dom = s["m_dom_rate"].astype(float).to_numpy()
        m_int = s["m_int_rate"].astype(float).to_numpy()
        m_tot = s["m_total_rate"].astype(float).to_numpy()
        ax.plot(ages, m_tot, color="grey", linewidth=1.0, linestyle="--",
                label="m_total (residual)")
        ax.plot(ages, m_dom, color="C0", linewidth=1.4, label="m_dom")
        ax.plot(ages, m_int, color="C3", linewidth=1.4, label="m_int")
        ax.axhline(0, color="black", linewidth=0.4)
        ax.set_title(f"{name} ({geoid}) — {sex}")
        ax.set_xlabel("age")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("rate per source-age person per year")
    axes[0].legend(loc="best")
    p_dom_val = float(sub["p_dom_county"].iloc[0])
    fig.suptitle(f"Decomposed migration rates by age — {name} "
                 f"(p_dom_county = {p_dom_val:+.3f})", y=1.02)
    fig.tight_layout()
    plt.show()

plot_decomp(decomp, WASHINGTON, "Washington")
"""),
    md("""
### 7d. QA + save
"""),
    code("""
def qa_decomp(d: pd.DataFrame) -> None:
    assert list(d.columns) == NET_MIGRATION_COMPONENTS_COLUMNS, (
        f"unexpected columns: {list(d.columns)}"
    )
    # m_dom + m_int == m_total cell-by-cell
    recon = d["m_dom_rate"].astype(float) + d["m_int_rate"].astype(float)
    err = (recon - d["m_total_rate"].astype(float)).abs().max()
    assert err < 1e-9, f"cell sum drift: max |m_dom + m_int - m_total| = {err}"
    # Every county that had m_total has m_dom_rate
    assert d["geoid"].nunique() == m["geoid"].nunique(), (
        "decomposition lost counties"
    )
    print(f"OK — decomposition QA: {d['geoid'].nunique()} counties, "
          f"{len(d):,} rows, max cell-sum drift {err:.2e}")

qa_decomp(decomp)

out_path = DATA_INTERIM / "net_migration_components.parquet"
decomp.to_parquet(out_path, index=False)
print(f"wrote {out_path}  ({len(decomp):,} rows)")
"""),
    # ---------------------------------------------------------------
    md("""
## Next steps

- **`src/popfc/models/cohort_component.py`** — the projection engine
  consuming survival_rates, asfr, and net_migration_rates.
- **Notebook 08 — county forecast**: run the engine for Washington +
  validation cohort to 2050.
- **Refinement (Phase 4)**: smooth raw migration rates with a
  Rogers-Castro model schedule (parametric mover-age curve) — single-
  county single-age estimates here are inevitably noisy.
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
