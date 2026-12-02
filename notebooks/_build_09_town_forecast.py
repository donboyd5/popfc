"""Generator for notebooks/09_town_forecast.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOK_PATH = Path(__file__).parent / "09_town_forecast.ipynb"


def md(s: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(s.strip("\n"))


CELLS = [
    md("""
# 09 — Town Forecast

**Goal.** Project each of Washington County's 17 towns (MCDs) forward 25
years from the county's launch year via Hamilton-Perry, constrained to
the county forecast from Notebook 08 for each of the three scenarios
(low, baseline, high).

## The launch rule

Towns launch from the **same year as the county: the latest year with a
published total** (2025 under Vintage 2025). The Census Bureau publishes
a total for every town every year but no town age × sex detail; the only
detail is the ACS 5-year file, centered on 2022. So the launch
population is an estimate built to agree with everything that is
published (§3): each town sums to its published launch-year total, and
the 17 towns sum to the county's published launch-year population in
every sex × age band.

## Method: Hamilton-Perry, v4

1. **Base structure** = ACS 2020-2024 5-year pyramid (centered 2022),
   rescaled so each town total matches the Census Bureau's 2022 town
   estimate (§1b), then **blended toward the county structure** with
   weight `w = P / (P + 8000)` (§1c). Against the 2010 and 2020
   censuses a small town's ACS age detail is mostly sampling noise;
   the blend cuts the error by about a third (Notebook 13 §7).
2. **Cohort change ratios** (CCRs) averaged across **10 5-year ACS
   vintage pairs**, then **shrunk toward the county-aggregate CCR**
   with weight `w = P / (P + 2000)` (§2b).
3. **Child-woman ratios** (CWRs), likewise shrunk toward the county CWR.
4. **Launch population** (§3): move the 2022 structure three fifths of
   the way to the model's 2027 projection, then fit it to the published
   2025 town totals and the county's 2025 age × sex population. Every
   value is labeled `estimated` and carries its provenance.
5. **Project** each town in 5-year steps from the launch year.
6. **IPF column constraint**: at each forecast year, scale towns per
   (sex, age band) so the cross-town sum matches the Notebook-08 county
   forecast pyramid for that scenario.

§4b shows what the input refinements change. §5c shows the sensitivity
to the CCR cap.

## Why Hamilton-Perry vs full cohort-component?

For small areas (Washington's smallest town has about 540 people),
single-year age-specific fertility/mortality/migration rates from
county-level data are extremely noisy when applied. Hamilton-Perry
sidesteps that by using empirical cohort change ratios that bake in
everything — births, deaths, AND migration. The constraint to the
county forecast ensures consistency.

## Output

- `data_interim/town_forecasts.parquet` — one row per (geoid, year,
  sex, age_band, scenario). Years are the launch year and every fifth
  year after it (2025, 2030, ..., 2050).
- `data_interim/town_launch_population.parquet` — launch-year age × sex
  population per town, with per-row provenance.
- `data_interim/town_launch_summary.parquet` — one row per town.
"""),
    # ---------------------------------------------------------------
    code("""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from popfc.constrain.ipf import apply_ipf_constraint
from popfc.data.acs import GEO_COUNTY_SUBDIVISION, load_acs5_group
from popfc.launch import latest_published_total_year
from popfc.launch_towns import (
    build_town_launch_population,
    check_town_launch_foots,
    town_launch_summary,
)
from popfc.models.hamilton_perry import (
    HP_PROJECTION_COLUMNS,
    aggregate_b01001_to_5yr_bands,
    aggregate_history_to_parent,
    child_woman_ratios,
    cohort_change_ratios,
    population_shrinkage_weights,
    project_one_county_hp,
    rescale_base_to_target,
    shrink_ccrs_toward_reference,
    shrink_cwr_toward_reference,
    shrink_structure_toward_parent,
    single_year_to_five_year_bands,
)
from popfc.paths import DATA_INTERIM, FULL_FIPS
from popfc.special_pop import (
    add_special_population,
    special_population_by_age,
    special_population_by_band,
    subtract_special_population,
)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)

WASHINGTON = FULL_FIPS
LATEST_VINTAGE_YEAR = 2024                    # ACS 2020-2024
PRIOR_VINTAGE_YEAR = LATEST_VINTAGE_YEAR - 5  # ACS 2015-2019
DETAIL_YEAR_TOWN = LATEST_VINTAGE_YEAR - 2    # center of the latest ACS: 2022
ACS_VINTAGE_LABEL = f"acs5_{LATEST_VINTAGE_YEAR - 4}_{LATEST_VINTAGE_YEAR}"
STEP_YEARS = 5
HORIZON_YEARS = 25
# LAUNCH_YEAR_TOWN and END_YEAR_TOWN are set in §3 from the published totals.

SCENARIOS = ("baseline", "low", "high")

# CCR cap — per-step clipping bounds on the cohort change ratio.
# - PRODUCTION (0.85, 1.20): allows ±15-20% change per 5-year step, compounding
#   to roughly (0.44, 2.49) over the 5-step horizon. Conservative enough that
#   small-sample ACS noise can't drive runaway projections, wide enough to
#   capture real demographic divergence between WashCo's southern and
#   northern towns.
# - LEGACY (0.5, 2.0): the library default and the original Phase-4 choice.
#   Allows halving or doubling per step, compounding up to 32x over the
#   horizon — too wide for stable-population rural counties, especially when
#   the 2020-2024 ACS vintage captures COVID-era rural in-migration that
#   the method then extrapolates as a permanent trend.
# We compute both in this notebook so you can see the sensitivity; only the
# PRODUCTION version is saved to data_interim/town_forecasts.parquet.
CCR_CAP_PRODUCTION = (0.85, 1.20)
CCR_CAP_LEGACY = (0.5, 2.0)

# v3 (Notebook-12 audit follow-up) shrinkage strength. w = P / (P + K).
# K = 2000 (the rural threshold) gives a 2,000-person town equal weight on
# its own CCR and the county reference; smaller towns lean county, larger
# towns lean local.
SHRINK_K = 2000.0

# Base-structure shrinkage strength (§1c), same form: w = P / (P + K).
# K = 8000 scored best against the 2010 and 2020 censuses across about
# 1,000 NY towns (Notebook 13 §7). Set to 0 to use each town's ACS
# structure unblended.
STRUCTURE_SHRINK_K = 8000.0
"""),
    # ---------------------------------------------------------------
    md("""
## 1. Load two ACS vintages for Washington MCDs
"""),
    code("""
acs_prior = load_acs5_group(
    "B01001", year=PRIOR_VINTAGE_YEAR,
    geography=GEO_COUNTY_SUBDIVISION,
    state_fips="36", county_fips="115",
)
acs_latest = load_acs5_group(
    "B01001", year=LATEST_VINTAGE_YEAR,
    geography=GEO_COUNTY_SUBDIVISION,
    state_fips="36", county_fips="115",
)

pop_prior_total  = aggregate_b01001_to_5yr_bands(acs_prior)
pop_latest_total = aggregate_b01001_to_5yr_bands(acs_latest)

# State prison population by town (Notebook 04 §7b). Prisoners do not age
# in place, so the town model runs without them; §3 adds them back at the
# launch-year level. Washington's two state prisons are both in Fort Ann.
custody = pd.read_parquet(DATA_INTERIM / "special_population.parquet")
special_town = special_population_by_band(special_population_by_age(custody, geo_col="mcd_geoid"))
special_town = special_town[special_town["geoid"].str.startswith(WASHINGTON)]
special_county = special_population_by_band(special_population_by_age(custody))
special_county = special_county[special_county["geoid"] == WASHINGTON]
assert np.allclose(special_town.groupby("year")["population"].sum(),
                   special_county.groupby("year")["population"].sum()), \
    "a Washington County prison has no town on file (popfc.data.nysdoccs.FACILITY_TOWNS)"
BAND_KEYS = ("geoid", "sex", "age_band_start")


def without_prisoners(frame, year, label):
    sp = special_town[special_town["year"] == year].drop(columns="year")
    return subtract_special_population(frame, sp, keys=BAND_KEYS, label=label)


pop_prior = without_prisoners(pop_prior_total, PRIOR_VINTAGE_YEAR - 2, "ACS prior vintage")
pop_latest = without_prisoners(pop_latest_total, DETAIL_YEAR_TOWN, "ACS latest vintage")
prison_by_year = special_town.groupby(["geoid", "year"])["population"].sum().unstack("year")
print("State prisoners by town (March 31 counts):")
print(prison_by_year[[y for y in prison_by_year.columns if y >= PRIOR_VINTAGE_YEAR - 2]]
      .round(0).astype(int).to_string())
print()

print(f"ACS {PRIOR_VINTAGE_YEAR-4}-{PRIOR_VINTAGE_YEAR}: {len(pop_prior):,} rows  "
      f"(midpoint ~{PRIOR_VINTAGE_YEAR-2})")
print(f"ACS {LATEST_VINTAGE_YEAR-4}-{LATEST_VINTAGE_YEAR}: {len(pop_latest):,} rows "
      f"(midpoint ~{LATEST_VINTAGE_YEAR-2})")
print(f"  17 MCDs × 2 sexes × 18 bands = {17*2*18} expected for each")
print()
# Sanity: per-town totals at the two time points.
totals_compare = (
    pop_latest.groupby("geoid")["population"].sum().rename(f"y{LATEST_VINTAGE_YEAR-2}")
    .to_frame()
    .join(pop_prior.groupby("geoid")["population"].sum().rename(f"y{PRIOR_VINTAGE_YEAR-2}"))
)
totals_compare["pct_change"] = 100 * (
    totals_compare[f"y{LATEST_VINTAGE_YEAR-2}"] / totals_compare[f"y{PRIOR_VINTAGE_YEAR-2}"] - 1
)
# Attach town names.
names = pop_latest[["geoid", "geography"]].drop_duplicates().set_index("geoid")
totals_compare = totals_compare.join(names)
totals_compare["town"] = totals_compare["geography"].str.split(",").str[0]
print(f"Town population change, ACS {PRIOR_VINTAGE_YEAR-2} → ACS {LATEST_VINTAGE_YEAR-2} (midpoints):")
print(totals_compare[["town", f"y{PRIOR_VINTAGE_YEAR-2}", f"y{LATEST_VINTAGE_YEAR-2}", "pct_change"]]
      .sort_values("pct_change")
      .to_string(index=False, float_format=lambda x: f"{x:.1f}"))
"""),
    # ---------------------------------------------------------------
    md("""
## 1b. Rescale the ACS base to PEP totals (v3 — audit follow-up #1)

The Notebook-12 audit found that for small towns the ACS 2020-2024
midpoint total can disagree materially with PEP's sub-est 2022 total
(Hampton +33%, Hartford -13%). Since Hamilton-Perry projects forward
from the base pyramid, a wrong base level propagates into every
forecast year. We rescale each town's ACS age × sex pyramid by a
single factor so the town total matches PEP sub-est 2022, preserving
the pyramid *shape* while fixing the *level*. PEP is the authoritative
small-area total; ACS is a 5-year sample with wide small-area MOE.
"""),
    code("""
town_hist = pd.read_parquet(DATA_INTERIM / "town_total_pop_history.parquet")
pep_base = town_hist[
    (town_hist["year"] == DETAIL_YEAR_TOWN)
    & (town_hist["source"] == "census_pep")
][["geoid", "population"]].copy()

# Rescale the full ACS pyramid to the published total, then set prisoners aside.
pop_latest_v3 = without_prisoners(
    rescale_base_to_target(pop_latest_total, pep_base), DETAIL_YEAR_TOWN, "rescaled ACS")

# Report the per-town rescale factors.
rf = (pop_latest_v3[["geoid", "rescale_factor"]].drop_duplicates()
      .merge(names.reset_index(), on="geoid", how="left"))
rf["town"] = rf["geography"].str.split(",").str[0]
rf["acs_total"] = rf["geoid"].map(pop_latest_total.groupby("geoid")["population"].sum())
rf["pep_total"] = rf["geoid"].map(pep_base.set_index("geoid")["population"])
print("ACS-base → PEP-base rescale factors (v3):")
print(rf[["town", "acs_total", "pep_total", "rescale_factor"]]
      .sort_values("rescale_factor")
      .to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
print()
n_big = (rf["rescale_factor"].sub(1).abs() > 0.10).sum()
print(f"{n_big} of {len(rf)} towns had |rescale − 1| > 10% (base-year disagreement).")
"""),
    # ---------------------------------------------------------------
    md("""
## 1c. Blend each town's age structure toward the county's (v4)

A town's ACS age × sex counts come from a small sample. Tested against
the 2010 and 2020 censuses (Notebook 13 §7), a small town's own ACS
structure is further from the full count than a blend of it with its
county's structure. We blend the shares, keeping each town's total:

> `share = w · share_town + (1 − w) · share_county`,  `w = P / (P + K)`

with `K = STRUCTURE_SHRINK_K` (8,000). Kingsbury (about 12,800 people)
keeps about 60% of its own structure; a town of 1,000 keeps about 11%.
The county structure here is the sum of the 17 towns' ACS pyramids; §3
then fits the result to the county's published age × sex population.
"""),
    code("""
if STRUCTURE_SHRINK_K > 0:
    base_structure = shrink_structure_toward_parent(pop_latest_v3, k=STRUCTURE_SHRINK_K)
else:
    base_structure = pop_latest_v3.assign(structure_weight=1.0,
                                          population_unblended=pop_latest_v3["population"])

sw_tbl = (base_structure.groupby("geoid")
          .agg(total=("population", "sum"), own_weight=("structure_weight", "first"),
               moved=("population_unblended", lambda x: 0.0))
          .join(names))
moved = (base_structure.assign(d=(base_structure["population"]
                                   - base_structure["population_unblended"]).abs())
         .groupby("geoid")["d"].sum() / 2)
sw_tbl["moved_pct"] = 100 * moved / sw_tbl["total"]
sw_tbl["town"] = sw_tbl["geography"].str.split(",").str[0]
print(f"Structure blend (K = {STRUCTURE_SHRINK_K:,.0f}): weight on the town's own ACS structure, and")
print("the share of the town's population the blend moves between sex × age cells:")
print(sw_tbl.sort_values("total")[["town", "total", "own_weight", "moved_pct"]]
      .to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
assert np.allclose(base_structure.groupby("geoid")["population"].sum(),
                   pop_latest_v3.groupby("geoid")["population"].sum())
"""),
    # ---------------------------------------------------------------
    md("""
## 2. CCRs and CWRs — multi-vintage averaging (v2 base for v3)

The multi-vintage method (introduced in Batch 6 of the post-V2025
review) averages cohort change ratios across **10 5-year vintage pairs**
from Batch 5's `town_agesex_history` (vintage midpoints 2007 → 2022, in
5-year steps). Each per-pair CCR is clipped to `(0.85, 1.20)` first, then
averaged. This damps the ACS small-area sampling noise that drives
extreme single-vintage CCRs in small towns much harder than clipping a
single pair could.

We also retain the **v1 single-vintage** CCRs (one pair: ACS 2015-2019 →
ACS 2020-2024) for the side-by-side comparison in §4b.
"""),
    code("""
from popfc.models.hamilton_perry import cohort_change_ratios_multi_vintage

# v2 — multi-vintage average (production).
agesex_history = pd.read_parquet(DATA_INTERIM / "town_agesex_history.parquet")
# Restrict to Washington MCDs for the projection step (faster + cleaner).
wash_history_total = agesex_history[agesex_history["geoid"].str.startswith("36115")].copy()
# Cohort change ratios describe residents, so take prisoners out of every
# vintage. Prison counts begin in 2008; the 2007-centered vintage uses 2008.
sp_hist = special_town.rename(columns={"year": "vintage_midpoint_year"})
sp_hist = pd.concat([sp_hist, sp_hist[sp_hist["vintage_midpoint_year"] == 2008]
                     .assign(vintage_midpoint_year=2007)])
sp_hist = sp_hist[sp_hist["vintage_midpoint_year"].isin(wash_history_total["vintage_midpoint_year"].unique())]
wash_history = subtract_special_population(
    wash_history_total, sp_hist, keys=("geoid", "vintage_midpoint_year", *BAND_KEYS[1:]),
    label="ACS town history")
ccr_v2 = cohort_change_ratios_multi_vintage(wash_history, cap=CCR_CAP_PRODUCTION)
# Carry geography column from the history frame so the projection helper
# can label projections.
geo_map = wash_history.groupby("geoid")["geography"].first().to_dict()

# v1 — single-vintage (kept for comparison).
ccr_v1 = cohort_change_ratios(pop_prior, pop_latest, cap=CCR_CAP_PRODUCTION)
ccr_v1_legacy = cohort_change_ratios(pop_prior, pop_latest, cap=CCR_CAP_LEGACY)
cwr = child_woman_ratios(pop_latest)

n_cohort_cells = ccr_v2.groupby(["geoid", "sex", "age_band_start"]).ngroups
print(f"v2 CCR rows: {len(ccr_v2):,}  ({n_cohort_cells} (geoid, sex, age) cells)")
print(f"  per-cell pairs averaged (distribution): {dict(ccr_v2['n_pairs'].value_counts().sort_index())}")
print()
print(f"v1 (single pair) CCR rows: {len(ccr_v1):,}")
print(f"CWR rows: {len(cwr):,}")
print()
print(f"v2 CCR summary (closed bands, production cap {CCR_CAP_PRODUCTION}):")
print(ccr_v2["ccr"].describe().round(3).to_string())
print()
print(f"v1 CCR summary (same cap):")
print(ccr_v1[ccr_v1["age_band_start"] != 85]["ccr"].describe().round(3).to_string())
print()
print(f"v1 legacy-cap {CCR_CAP_LEGACY} CCR summary (for reference):")
print(ccr_v1_legacy[ccr_v1_legacy["age_band_start"] != 85]["ccr"].describe().round(3).to_string())
print()
print("CWR summary:")
print(cwr["cwr"].describe().to_string())
"""),
    # ---------------------------------------------------------------
    md("""
## 2b. Shrink town CCRs toward the county reference (v3 — audit follow-up #3)

The audit showed all 17 towns carry meaningful CCR sampling noise
(median coefficient of variation > 0.20 across the 10 vintage pairs;
Putnam/Dresden/White Creek exceed 0.50), and that Whitehall's +36%
projection rests on one anomalously large 30-34 cohort in the ACS
2018-2022 pyramid. Standard small-area estimation: treat each town's
CCR as a noisy estimate and shrink it toward the much more stable
county-aggregate CCR.

We build the county reference from the *same* ACS town history
aggregated to one geography (so it's directly comparable — same
source, same vintages, same bands), then blend per town:

> `ccr_shrunk = w · ccr_town + (1 − w) · ccr_county`,  `w = P / (P + K)`

with `K = SHRINK_K` (2,000). A 2,000-person town weights its own CCR
and the county reference equally; smaller towns lean county, larger
towns lean local.
"""),
    code("""
# County-aggregate CCR reference from the same ACS town history.
parent_history = aggregate_history_to_parent(
    wash_history, parent_geoid=WASHINGTON,
    parent_geography="Washington County (MCD aggregate)",
)
ccr_parent = cohort_change_ratios_multi_vintage(parent_history, cap=CCR_CAP_PRODUCTION)

shrink_weights = population_shrinkage_weights(pop_latest, k=SHRINK_K)
ccr_v3 = shrink_ccrs_toward_reference(ccr_v2, ccr_parent, town_weights=shrink_weights)

# Shrink the child-woman ratio too — it's the births engine and is even
# noisier than CCRs at the town scale (both numerator and denominator are
# small ACS counts). Whitehall's CWR is ~0.42 vs the county's ~0.24, which
# is what drives its spurious growth under v2.
pop_latest_county_agg = pop_latest.groupby(
    ["sex", "age_band_start", "age_band_end"], as_index=False
)["population"].sum()
pop_latest_county_agg["geoid"] = WASHINGTON
pop_latest_county_agg["geography"] = "Washington County (MCD aggregate)"
cwr_county = child_woman_ratios(pop_latest_county_agg)
cwr_v3 = shrink_cwr_toward_reference(cwr, cwr_county, town_weights=shrink_weights)

print("CWR shrinkage — town vs county reference (children 0-4 per woman 15-49):")
cwr_cmp = cwr_v3.pivot_table(index="geoid", columns="sex", values=["cwr_town", "cwr"])
cwr_cmp.columns = [f"{a}_{b}" for a, b in cwr_cmp.columns]
cwr_cmp["town"] = cwr_cmp.index.map(names["geography"].to_dict()).str.split(",").str[0]
cwr_cmp["total_town"] = cwr_cmp["cwr_town_M"] + cwr_cmp["cwr_town_F"]
cwr_cmp["total_shrunk"] = cwr_cmp["cwr_M"] + cwr_cmp["cwr_F"]
print(f"  County reference total CWR: {cwr_county['cwr'].sum():.4f}")
print(cwr_cmp.sort_values("total_town", ascending=False)
      [["town", "total_town", "total_shrunk"]].head(6)
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print()
print(f"County-reference CCR rows: {len(ccr_parent):,}")
print(f"County-reference CCR summary (closed bands):")
print(ccr_parent[ccr_parent['age_band_start'] != 85]['ccr'].describe().round(3).to_string())
print()
print("Per-town shrinkage weight (w = P / (P + 2000)):")
sw = shrink_weights.rename("w").to_frame()
sw["town"] = sw.index.map(names["geography"].to_dict()).str.split(",").str[0]
print(sw.sort_values("w")[["town", "w"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print()
# How much did shrinkage move each town's mean CCR?
move = (ccr_v3.assign(delta=(ccr_v3["ccr"] - ccr_v3["ccr_town"]).abs())
        .groupby("geoid")["delta"].mean().rename("mean_abs_ccr_shift"))
move = move.to_frame()
move["town"] = move.index.map(names["geography"].to_dict()).str.split(",").str[0]
print("Mean |CCR shift| from shrinkage, by town (largest first):")
print(move.sort_values("mean_abs_ccr_shift", ascending=False)
      [["town", "mean_abs_ccr_shift"]].head(8)
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
"""),
    # ---------------------------------------------------------------
    md("""
## 3. Launch population — latest published totals, with provenance

`LAUNCH_YEAR_TOWN` is the latest year with a published total for every
town, and it must equal the county forecast's launch year. For that year
we have, from the Census Bureau, each town's total and the county's
age × sex population. We do not have town age × sex detail. So:

1. Run the town model one step from the ACS center year (2022 → 2027).
2. Move the 2022 structure toward the 2027 projection by the share of
   the step that has elapsed at the launch year (3 of 5 years for 2025).
3. Fit the result to both sets of published numbers at once (iterative
   proportional fitting): each town sums to its published total, and the
   towns sum to the county's population in every sex × age band.

`launch_and_project` does this and then projects on from the launch year
in 5-year steps. We run it for the **production** inputs (blended
structure, shrunk CCRs and CWR) and for the **unrefined** inputs (raw
ACS structure, unshrunk CCRs and CWR) so §4b can show what the
refinements change.
"""),
    code("""
county_forecasts = pd.read_parquet(DATA_INTERIM / "county_forecasts.parquet")
county_launch = pd.read_parquet(DATA_INTERIM / "launch_population.parquet")
county_launch = county_launch[county_launch["geoid"] == WASHINGTON]
pep_towns = town_hist[(town_hist["source"] == "census_pep")
                      & town_hist["geoid"].isin(names.index)]

LAUNCH_YEAR_TOWN = latest_published_total_year(pep_towns)
assert LAUNCH_YEAR_TOWN == int(county_forecasts["year"].min()) == int(county_launch["year"].iloc[0]), (
    "town totals and the county forecast disagree on the launch year; rerun Notebook 08"
)
END_YEAR_TOWN = LAUNCH_YEAR_TOWN + HORIZON_YEARS
assert END_YEAR_TOWN <= int(county_forecasts["year"].max())
print(f"town launch year: {LAUNCH_YEAR_TOWN} (latest published town totals); "
      f"ACS structure centered on {DETAIL_YEAR_TOWN}; forecast to {END_YEAR_TOWN}")

parent_agesex = single_year_to_five_year_bands(county_launch[["sex", "age", "population"]])
assert LAUNCH_YEAR_TOWN in set(special_town["year"]), "no state prison counts for the launch year"
special_launch = special_town.loc[special_town["year"] == LAUNCH_YEAR_TOWN,
                                  ["geoid", "sex", "age_band_start", "population"]]
PARENT_LABEL = (
    f"Washington County's {county_launch['value_status'].iloc[0]} {LAUNCH_YEAR_TOWN} "
    f"age × sex population ({county_launch['source'].iloc[0]} {county_launch['vintage'].iloc[0]})"
)
print("county control:", PARENT_LABEL, f"— total {parent_agesex['population'].sum():,.0f}")


def _hp_project_all(ccr_frame, cwr_frame, base_pop, base_year, end_year, label):
    proj_list = []
    for geoid, name in names["geography"].items():
        town_pop = base_pop[base_pop["geoid"] == geoid]
        proj_list.append(project_one_county_hp(
            town_pop, ccr_frame, cwr_frame,
            base_year=base_year, end_year=end_year,
            geoid=geoid, geography=name.split(",")[0],
            scenario="unconstrained", projection_vintage=label,
        ))
    return pd.concat(proj_list, ignore_index=True)


def residents(launch_frame):
    # The launch population without state prisoners: what the town model projects.
    return launch_frame.assign(
        population=launch_frame["population"].astype(float)
        - launch_frame["special_population"].astype(float))


def launch_and_project(ccr_frame, cwr_frame, base_pop, label):
    step = _hp_project_all(ccr_frame, cwr_frame, base_pop,
                           DETAIL_YEAR_TOWN, DETAIL_YEAR_TOWN + STEP_YEARS, label)
    launch_frame = build_town_launch_population(
        step[step["year"] == DETAIL_YEAR_TOWN], pep_towns, parent_agesex,
        detail_year=DETAIL_YEAR_TOWN, launch_year=LAUNCH_YEAR_TOWN,
        projected=step[step["year"] == DETAIL_YEAR_TOWN + STEP_YEARS],
        step_years=STEP_YEARS, detail_source="census_acs5",
        detail_vintage=ACS_VINTAGE_LABEL, parent_label=PARENT_LABEL,
        special=special_launch,
    )
    check_town_launch_foots(launch_frame, parent_agesex)
    projected = _hp_project_all(ccr_frame, cwr_frame, residents(launch_frame),
                                LAUNCH_YEAR_TOWN, END_YEAR_TOWN, label)
    return launch_frame, projected


# Production: blended structure + shrunk CCRs + shrunk CWR.
town_launch, unconstrained = launch_and_project(ccr_v3, cwr_v3, base_structure, "hp_v4_launch")
# Unrefined: raw ACS structure, multi-vintage CCRs and CWR without shrinkage.
town_launch_v2, unconstrained_v2 = launch_and_project(ccr_v2, cwr, pop_latest, "hp_v2_multivintage")

launch_tbl = town_launch_summary(town_launch)
print()
print(f"Town launch population, {LAUNCH_YEAR_TOWN} — status: "
      f"{sorted(town_launch['value_status'].unique())}; method: {town_launch['method'].iloc[0]}")
print(launch_tbl[["geoid", "geography", "population", "raw_total", "control_total",
                  "control_factor", "detail_year", "control_vintage"]]
      .to_string(index=False, float_format=lambda x: f"{x:,.4f}" if abs(x) < 10 else f"{x:,.0f}"))
print()
print(f"sum of towns: {launch_tbl['population'].sum():,.1f}; "
      f"county published total: {parent_agesex['population'].sum():,.1f}")
print()
print("Kingsbury — how we built the launch population:")
print(" ", launch_tbl.loc[launch_tbl["geography"] == "Kingsbury town", "notes"].iloc[0])
"""),
    code("""
# Diagnostics: (1) how far the published totals moved each town's level;
# (2) how far the fit moved individual cells; (3) three towns' age profiles.
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
lt = launch_tbl.assign(dev=100 * (launch_tbl["control_factor"] - 1)).sort_values("dev")
axes[0].barh(lt["geography"].str.replace(" town", ""), lt["dev"], color="C0")
axes[0].axvline(0, color="black", linewidth=0.6)
axes[0].set_xlabel("published total vs aged ACS-based total (%)")
axes[0].set_title(f"Level adjustment to the published {LAUNCH_YEAR_TOWN} town total")
axes[0].grid(True, alpha=0.3, axis="x")

cell = town_launch.assign(
    ratio=town_launch["population"].astype(float)
    / (town_launch["raw_population"].astype(float)
       * town_launch["geoid"].map(launch_tbl.set_index("geoid")["control_factor"]))
)
by_band = cell.groupby(["age_band_start", "sex"])["ratio"].median().unstack("sex")
axes[1].plot(by_band.index, by_band["M"], marker="o", label="male")
axes[1].plot(by_band.index, by_band["F"], marker="o", label="female")
axes[1].axhline(1, color="black", linewidth=0.6)
axes[1].set_xlabel("age band start")
axes[1].set_ylabel("median cell adjustment beyond the level factor")
axes[1].set_title("Shape adjustment to the county's published age × sex")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

for i, town in enumerate(["Kingsbury town", "Whitehall town", "Putnam town"]):
    g = names.index[names["geography"].str.startswith(town)][0]
    acs = pop_latest_v3[pop_latest_v3["geoid"] == g].groupby("age_band_start")["population"].sum()
    lau = town_launch[town_launch["geoid"] == g].groupby("age_band_start")["population"].sum().astype(float)
    axes[2].plot(acs.index, 100 * acs / acs.sum(), color=f"C{i}", linestyle=":", linewidth=1.2)
    axes[2].plot(lau.index, 100 * lau / lau.sum(), color=f"C{i}", linewidth=1.8,
                 label=town.replace(" town", ""))
axes[2].set_xlabel("age band start"); axes[2].set_ylabel("% of town population")
axes[2].set_title(f"Age profile: ACS {DETAIL_YEAR_TOWN} (dotted) vs launch {LAUNCH_YEAR_TOWN} (solid)")
axes[2].legend(); axes[2].grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

print("Largest cell adjustments beyond the level factor (ratio far from 1 = outlier):")
print(cell.assign(town=cell["geography"])
      .loc[(cell["ratio"] - 1).abs().sort_values(ascending=False).index]
      [["geoid", "town", "sex", "age_band_start", "raw_population", "population", "ratio"]]
      .head(8).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
print()
flagged = launch_tbl[launch_tbl["notes"].str.contains("Caution")]
print(f"Towns the builder flags (published total more than 10% from the pre-fit total): {len(flagged)}")
for _, r in flagged.iterrows():
    print(f"  {r['geoid']} {r['geography']}: {r['notes'].split('Caution: ')[1]}")
"""),
    md("""
**Reading the launch diagnostics.**

- **Fort Ann.** Its published total fell from 5,530 in 2022 to 4,247
  in 2025 because Great Meadow Correctional Facility emptied and closed
  (state prison count in the town: 1,761 in 2022, 640 in 2025). We set
  the prisoners aside before every step above and add the 2025 count
  back by age and sex (`special_population` in the launch file), so the
  closure no longer distorts Fort Ann's residents or the other towns.
  Fort Ann's residents still come out 6% below the pre-fit figure: the
  Census Bureau's timing of the prison drawdown differs from the
  March 31 prison counts by a year or so. Against the 2020 Census,
  setting prisoners aside cut Fort Ann's error from 13.5% to 4.2%
  (Notebook 13 §7).
- **Ages 85 and over are cut by about 40% in every town.** The CCR cap
  (0.85 to 1.20) is a floor as well as a ceiling, and at the oldest
  ages the true five-year survival ratio is well below 0.85. So the
  town model keeps too many of the oldest people alive, and the fit to
  the county's published age × sex population removes them again, by
  the same proportion in every town. The launch values are not
  affected; the pre-fit `raw_population` at ages 85+ is overstated.
- **The other towns move little:** published totals within 4% of the
  pre-fit totals, and cell adjustments of a few percent.
"""),
    # ---------------------------------------------------------------
    md("""
### Unconstrained town total trajectories
"""),
    code("""
unc_totals = (
    unconstrained.groupby(["geoid", "geography", "year"])["population"].sum().reset_index()
)
# County sum check.
county_sum_by_year = unc_totals.groupby("year")["population"].sum()
print("Sum of unconstrained town projections, by year:")
print(county_sum_by_year.astype(int).to_string())
"""),
    # ---------------------------------------------------------------
    md("""
## 4. Apply the IPF constraint per scenario

The Notebook 08 county forecast publishes population by (year, scenario,
sex, single year of age). The town projection lives at (year, scenario,
sex, 5-year age band), so we first **sum the county forecast to 5-year
bands**, then apply **IPF** column-only: per (sex, age band), scale all
towns so the sum equals the county target at that cell. The town
pyramids' *shapes* are preserved as much as possible; the *level* of
each (sex, age) marginal matches the county forecast.

The launch year is already fitted to the county's published age × sex
population and to the published town totals (§3), identically in every
scenario.
"""),
    code("""
county_bands = single_year_to_five_year_bands(
    county_forecasts[county_forecasts["geoid"] == WASHINGTON]
    [["year", "scenario", "sex", "age", "population"]]
)
wash_county = county_bands.groupby(["year", "scenario"])["population"].sum().reset_index()
# The county forecast holds its prison population at the launch-year level
# (Notebook 08 §1a); the towns are fitted to the rest.
county_prison = special_launch.groupby(["sex", "age_band_start"])["population"].sum().rename("_prison")
county_bands_residents = county_bands.join(county_prison, on=["sex", "age_band_start"])
county_bands_residents["population"] = (
    county_bands_residents["population"].astype(float) - county_bands_residents["_prison"].fillna(0.0))
county_bands_residents = county_bands_residents.drop(columns="_prison")
assert (county_bands_residents["population"] >= 0).all()
constraint_years = list(range(LAUNCH_YEAR_TOWN + STEP_YEARS, END_YEAR_TOWN + 1, STEP_YEARS))
FORECAST_COLUMNS = HP_PROJECTION_COLUMNS + ["constraint_factor", "constraint_applied"]


def constrain_to_county(unconstrained_frame, launch_frame, label):
    frames, convergence = [], []
    cell_cols = ["geoid", "geography", "sex", "age_band_start", "age_band_end", "population"]
    for scen in SCENARIOS:
        for year in constraint_years:
            target = county_bands_residents[(county_bands_residents["scenario"] == scen)
                                            & (county_bands_residents["year"] == year)]
            seed = unconstrained_frame[unconstrained_frame["year"] == year][cell_cols].copy()
            result = apply_ipf_constraint(
                seed, column_targets=target[["sex", "age_band_start", "population"]],
                column_dims=("sex", "age_band_start"),
            )
            adj = result.adjusted.copy()
            adj["year"] = int(year)
            frames.append(adj.assign(scenario=scen))
            convergence.append({"year": year, "scenario": scen, "converged": result.converged,
                                "iterations": result.iterations,
                                "max_abs_change": result.max_abs_change})
        frames.append(residents(launch_frame)[cell_cols].assign(year=LAUNCH_YEAR_TOWN, scenario=scen))
    out = add_special_population(pd.concat(frames, ignore_index=True), special_launch, keys=BAND_KEYS)
    out["population"] = out["population"].astype("Float64")
    out["projection_vintage"] = label
    # Per-cell factors are not uniform under IPF; 1.0 is a placeholder kept for schema stability.
    out["constraint_factor"] = 1.0
    out["constraint_applied"] = True
    return out[FORECAST_COLUMNS], pd.DataFrame(convergence)


town_forecasts, ipf_convergence = constrain_to_county(unconstrained, town_launch, "hp_v4_launch")
print(f"town_forecasts rows: {len(town_forecasts):,}")
print(f"  scenarios: {sorted(town_forecasts['scenario'].unique())}")
print(f"  years: {sorted(town_forecasts['year'].unique())}")
print()
print("IPF convergence:")
print(ipf_convergence.to_string(index=False))
"""),
    # ---------------------------------------------------------------
    md("""
### Verify constraint identity
"""),
    code("""
chk = (
    town_forecasts.groupby(["year", "scenario"])["population"]
    .sum().reset_index()
    .pivot_table(index="year", columns="scenario", values="population")
)
print("Sum of constrained town pops (by year × scenario):")
print(chk.round(0).astype(int).to_string())
print()
# Compare to county forecast totals.
county_pv = wash_county.pivot_table(index="year", columns="scenario", values="population")
print("County forecast totals (Notebook 08) at the same years:")
print(county_pv.loc[constraint_years].round(0).astype(int).to_string())
"""),
    # ---------------------------------------------------------------
    md("""
## 4b. What the input refinements change

The **unrefined** path uses each town's raw ACS structure and its own
multi-vintage CCRs and CWR. The **production** path adds the structure
blend (§1c) and the CCR and CWR shrinkage (§2b). Both launch from the
same published town totals and are IPF-constrained to the same county
forecast, so the launch totals and the county total are identical. What
differs is each town's age structure and its cohort change ratios, and
therefore how the county's decline is shared out among the towns.
"""),
    code("""
town_forecasts_v2, _ = constrain_to_county(unconstrained_v2, town_launch_v2, "hp_v2_multivintage")

def _yr_totals(df, year):
    return df[df["year"] == year].groupby(["geoid", "geography"])["population"].sum().astype(float)

b_v2 = town_forecasts_v2[town_forecasts_v2["scenario"] == "baseline"]
b_v3 = town_forecasts[town_forecasts["scenario"] == "baseline"]
cmp = pd.DataFrame({
    "launch": _yr_totals(b_v3, LAUNCH_YEAR_TOWN).round(0).astype(int),
    "unrefined_end": _yr_totals(b_v2, END_YEAR_TOWN).round(0).astype(int),
    "production_end": _yr_totals(b_v3, END_YEAR_TOWN).round(0).astype(int),
})
assert np.allclose(_yr_totals(b_v2, LAUNCH_YEAR_TOWN), _yr_totals(b_v3, LAUNCH_YEAR_TOWN))
cmp["v2_pct"] = 100 * (cmp["unrefined_end"] / cmp["launch"] - 1)
cmp["v3_pct"] = 100 * (cmp["production_end"] / cmp["launch"] - 1)
cmp = cmp.reset_index()
cmp["town"] = cmp["geography"].str.replace(" town", "")
print(f"Washington towns — unrefined vs production, {LAUNCH_YEAR_TOWN} → {END_YEAR_TOWN} baseline:")
print(cmp[["geoid", "town", "launch", "unrefined_end", "production_end", "v2_pct", "v3_pct"]]
      .sort_values("v3_pct")
      .to_string(index=False, float_format=lambda x: f"{x:+.1f}"))
print()
print(f"spread across towns of % change: unrefined {cmp['v2_pct'].min():+.1f} to {cmp['v2_pct'].max():+.1f}; "
      f"production {cmp['v3_pct'].min():+.1f} to {cmp['v3_pct'].max():+.1f}")
"""),
    code("""
fig, ax = plt.subplots(figsize=(11, 6))
order = cmp.sort_values("v3_pct")["town"].tolist()
y_pos = np.arange(len(order))
v2_pcts = cmp.set_index("town").loc[order, "v2_pct"].astype(float)
v3_pcts = cmp.set_index("town").loc[order, "v3_pct"].astype(float)
ax.barh(y_pos - 0.2, v2_pcts.to_numpy(), height=0.4,
        color="C3", alpha=0.7, label="unrefined (raw ACS structure, town CCRs and CWR)")
ax.barh(y_pos + 0.2, v3_pcts.to_numpy(), height=0.4,
        color="C0", alpha=0.85, label="production (blended structure, shrunk CCRs and CWR)")
ax.axvline(0, color="black", linewidth=0.6)
ax.set_yticks(y_pos)
ax.set_yticklabels(order)
ax.set_xlabel(f"% population change {LAUNCH_YEAR_TOWN} → {END_YEAR_TOWN} (baseline scenario)")
ax.set_title("Washington towns — unrefined vs production inputs")
ax.grid(True, alpha=0.3, axis="x")
ax.legend(loc="lower right", fontsize=9)
fig.tight_layout()
plt.show()
"""),
    md("""
**Reading the comparison.** Production (blue) pulls the towns toward the
county-wide rate of change. The unrefined inputs (red) spread them
further apart, and Notebook 12 traced the widest of those gaps to ACS
sampling noise in single cohorts (Whitehall's 30-34 cohort and its
child-woman ratio), not to demographic differences we can verify.

The county total is the same in both — IPF constrains the cross-town
sum to the same Notebook 08 forecast.
"""),
    # ---------------------------------------------------------------
    md("""
## 5. Town trajectories — baseline scenario
"""),
    code("""
fig, ax = plt.subplots(figsize=(12, 6))
baseline = town_forecasts[town_forecasts["scenario"] == "baseline"]
totals_baseline = baseline.groupby(["geoid", "geography", "year"])["population"].sum().reset_index()
for geoid, g in totals_baseline.groupby("geoid"):
    g = g.sort_values("year")
    ax.plot(g["year"], g["population"], marker="o", markersize=3, linewidth=1.2,
            label=g["geography"].iloc[0])
ax.set_xlabel("year")
ax.set_ylabel("population")
ax.set_title("Washington County towns — Hamilton-Perry projection (baseline scenario)")
ax.grid(True, alpha=0.3)
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
fig.tight_layout()
plt.show()
"""),
    md("""
### 5a. Every town: history joined to forecast

One panel per town. Black: the Census Bureau's published July 1
estimates (Vintage 2025, 2020 onward). Grey dots: ACS 5-year totals at
the midpoint year, which are survey averages and noisier. Colored
lines: the three scenarios. A forecast line that leaves the launch
point at a sharp angle to the history is the thing to look for.
"""),
    code("""
from popfc.paths import PROJECT_ROOT

town_totals_all = (
    town_forecasts.groupby(["scenario", "geoid", "geography", "year"])["population"]
    .sum().astype(float).reset_index()
)
hist_w = town_hist[town_hist["geoid"].isin(town_totals_all["geoid"].unique())]
published = hist_w[hist_w["source"] == "census_pep"]
acs_mid = hist_w[hist_w["source"] == "census_acs5"]
scen_colors = {"low": "C3", "baseline": "C0", "high": "C2"}
towns_sorted = (
    town_totals_all[(town_totals_all["scenario"] == "baseline")
                    & (town_totals_all["year"] == LAUNCH_YEAR_TOWN)]
    .sort_values("population", ascending=False)[["geoid", "geography"]]
)

fig, axes = plt.subplots(5, 4, figsize=(17, 16))
axes = axes.ravel()
for ax, (geoid, name) in zip(axes, towns_sorted.itertuples(index=False)):
    a = acs_mid[acs_mid["geoid"] == geoid].sort_values("year")
    ax.plot(a["year"], a["population"], "o", color="0.65", markersize=3, label="ACS 5-year (midpoint year)")
    h = published[published["geoid"] == geoid].sort_values("year")
    ax.plot(h["year"], h["population"], color="black", linewidth=1.8, label="published estimate")
    for scen, color in scen_colors.items():
        f = town_totals_all[(town_totals_all["geoid"] == geoid)
                            & (town_totals_all["scenario"] == scen)].sort_values("year")
        ax.plot(f["year"], f["population"], color=color, linewidth=1.5, marker="o", markersize=2.5,
                label=f"forecast: {scen}")
    ax.axvline(LAUNCH_YEAR_TOWN, color="grey", linewidth=0.6)
    ax.set_title(name.replace(" town", ""), fontsize=10)
    ax.grid(True, alpha=0.3)
handles, labels = axes[0].get_legend_handles_labels()
for ax in axes[len(towns_sorted):]:
    ax.axis("off")
axes[-1].legend(handles, labels, loc="center", fontsize=10, frameon=False)
fig.suptitle("Washington County towns — history and forecast to 2050, three scenarios", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig(PROJECT_ROOT / "notebooks" / "figures" / "forecast_towns.png", dpi=110)
plt.show()
"""),
    # ---------------------------------------------------------------
    md("""
### 5b. Indexed comparison — selected towns, annual interpolation

Compare growth trajectories across a subset of towns on a single chart by
indexing each town's population to its launch-year value = 100. Indexing
removes the size-difference distortion (Kingsbury at ~12.8k would
otherwise dominate Jackson at ~1.7k) and lets us read shape directly.

**Selected towns**:
- *Southern* — Cambridge, White Creek, Jackson, Salem, Greenwich
- *Northern* — Granville, Kingsbury (the largest town in the county, picked
  for the size-and-trend contrast against the smaller southern towns)

**Interpolation method**. The Hamilton-Perry projector emits 5-year
endpoints, and Notebook 08's county forecast emits annual values. We
linearly interpolate each town's population between its 5-year endpoints
to get annual values, then rescale every year so the annual town totals
sum exactly to the annual county forecast. The rescaling factor at each
year is `county_annual_target / sum_of_interpolated_towns`, applied
uniformly to all 17 towns at that year. At the launch year and at every
5-year endpoint the factor is 1: the towns already sum to the county.
"""),
    code("""
SELECTED_SOUTHERN = ["Cambridge town", "White Creek town", "Jackson town",
                     "Salem town", "Greenwich town"]
SELECTED_NORTHERN = ["Granville town", "Kingsbury town"]
SELECTED_TOWNS = SELECTED_SOUTHERN + SELECTED_NORTHERN
ANNUAL_YEARS = list(range(LAUNCH_YEAR_TOWN, END_YEAR_TOWN + 1))
ENDPOINT_YEARS = [LAUNCH_YEAR_TOWN] + constraint_years

county_target = (
    wash_county[wash_county["scenario"] == "baseline"]
    .set_index("year")["population"].astype(float).reindex(ANNUAL_YEARS)
)
assert county_target.notna().all()


def annual_town_totals(forecast_frame):
    totals = (forecast_frame[forecast_frame["scenario"] == "baseline"]
              .groupby(["geography", "year"])["population"].sum().astype(float).reset_index())
    wide = totals.pivot(index="geography", columns="year", values="population")
    annual = wide.reindex(columns=ANNUAL_YEARS).interpolate(
        method="linear", axis=1, limit_area="inside")
    return annual.multiply(county_target / annual.sum(axis=0), axis=1)


town_constrained = annual_town_totals(town_forecasts)
check = pd.DataFrame({
    "town_sum_after_rescale": town_constrained.sum(axis=0).round(1),
    "county_target": county_target.round(1),
    "diff": (town_constrained.sum(axis=0) - county_target).round(6),
})
print("Constraint check — annual town sums vs county target (should match exactly):")
print(check.loc[[LAUNCH_YEAR_TOWN, LAUNCH_YEAR_TOWN + 1, LAUNCH_YEAR_TOWN + 5,
                 LAUNCH_YEAR_TOWN + 10, LAUNCH_YEAR_TOWN + 15, END_YEAR_TOWN]].to_string())

town_indexed = town_constrained.div(town_constrained[LAUNCH_YEAR_TOWN], axis=0) * 100.0
county_indexed = county_target / county_target.loc[LAUNCH_YEAR_TOWN] * 100.0
"""),
    code("""
southern_colors = plt.cm.Blues(np.linspace(0.45, 0.95, len(SELECTED_SOUTHERN)))
northern_colors = plt.cm.Reds(np.linspace(0.55, 0.90, len(SELECTED_NORTHERN)))


def plot_indexed(ax, indexed, title):
    for town, color in zip(SELECTED_SOUTHERN, southern_colors):
        line = indexed.loc[town]
        ax.plot(line.index, line.values, color=color, linewidth=1.8, marker="o", markersize=2.5,
                label=f"S: {town.replace(' town','')}")
    for town, color in zip(SELECTED_NORTHERN, northern_colors):
        line = indexed.loc[town]
        ax.plot(line.index, line.values, color=color, linewidth=1.8, marker="o", markersize=2.5,
                label=f"N: {town.replace(' town','')}")
    ax.plot(county_indexed.index, county_indexed.values, color="black", linewidth=1.4,
            linestyle="--", alpha=0.7, label="WashCo county (reference)")
    ax.axhline(100, color="grey", linewidth=0.5)
    for y in ENDPOINT_YEARS:
        ax.axvline(y, color="grey", linewidth=0.3, alpha=0.4)
    ax.set_xlabel("year")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis="y")


fig, ax = plt.subplots(figsize=(12, 6.5))
plot_indexed(ax, town_indexed,
             "Selected Washington County towns — indexed population trajectories, baseline scenario\\n"
             "(linear interpolation between 5-year endpoints, rescaled annually to county total)")
ax.set_ylabel(f"indexed population ({LAUNCH_YEAR_TOWN} = 100)")
ax.legend(loc="best", fontsize=9, ncol=2)
fig.tight_layout()
plt.show()

print()
print(f"Indexed values at 5-year endpoints ({LAUNCH_YEAR_TOWN} = 100):")
print(town_indexed.loc[SELECTED_TOWNS, ENDPOINT_YEARS].round(1).to_string())
print()
abs_table = pd.DataFrame({
    f"pop_{LAUNCH_YEAR_TOWN}": town_constrained.loc[SELECTED_TOWNS, LAUNCH_YEAR_TOWN].round(0).astype(int),
    f"pop_{END_YEAR_TOWN}": town_constrained.loc[SELECTED_TOWNS, END_YEAR_TOWN].round(0).astype(int),
    "abs_change": (town_constrained.loc[SELECTED_TOWNS, END_YEAR_TOWN]
                   - town_constrained.loc[SELECTED_TOWNS, LAUNCH_YEAR_TOWN]).round(0).astype(int),
    "pct_change": ((town_constrained.loc[SELECTED_TOWNS, END_YEAR_TOWN]
                    / town_constrained.loc[SELECTED_TOWNS, LAUNCH_YEAR_TOWN] - 1) * 100).round(1),
})
print(f"Absolute {LAUNCH_YEAR_TOWN} → {END_YEAR_TOWN} (for size context):")
print(abs_table.to_string())
"""),
    md("""
**Reading the plot.** Lines above 100 are towns that grow relative to the
launch year; lines below 100 are towns that decline. The dashed black
line is the Washington County total, providing a reference. Towns whose
lines sit above the county line are gaining share within the county;
those below it are losing share.

**Read these town-level numbers for *insight*, not prediction.** The
launch-year totals are the Census Bureau's. Everything after that is the
Hamilton-Perry method extrapolating ACS-based cohort change ratios for
25 years. At the town level — especially for towns under ~3,000
population — that can amplify recent trends and ACS sampling noise into
a trajectory the model cannot validate. The county-level total
(cohort-component) is the predictive output we trust; the town-level
breakdown is descriptive context for thinking about *which* parts of the
county are growing or declining.

Method-driven caveats:
- The interpolation is *linear* between 5-year endpoints, so within each
  5-year block the trajectory is a straight line by construction. The
  kinks at the endpoints are interpolation artifacts, not modeled
  inflection points.
- Annual rescaling to the county total uses a *uniform* per-year factor
  across all 17 towns.
"""),
    # ---------------------------------------------------------------
    md("""
### 5c. Sensitivity to the CCR cap

The Hamilton-Perry projector clips CCRs to a band before iterating them
forward. The library default cap is wide — (0.5, 2.0) per 5-year step —
which allows ratios to halve or double each step and **compound up to
32x over the 5-step horizon**. For rural towns whose ACS vintages happen
to capture COVID-era in-migration, a single-pair CCR under that cap
grows runaway.

The production cap (0.85, 1.20) compresses CCRs to roughly ±15-20% per
step, compounding to about (0.44, 2.49) over the horizon. This still
captures real demographic differences between southern (Capital District
spillover) and northern Washington but cuts off the small-sample noise.

Below: the same 7 selected towns under the legacy path (single ACS
vintage pair, wide cap, raw ACS structure, no shrinkage) and the
production path. Both launch from the same published totals and are
constrained to the same baseline county forecast.
"""),
    code("""
town_launch_legacy, unconstrained_legacy = launch_and_project(
    ccr_v1_legacy, cwr, pop_latest, f"hp_legacy_cap{CCR_CAP_LEGACY}")
town_forecasts_legacy, _ = constrain_to_county(
    unconstrained_legacy, town_launch_legacy, f"hp_legacy_cap{CCR_CAP_LEGACY}")
town_constrained_legacy = annual_town_totals(town_forecasts_legacy)
town_indexed_legacy = town_constrained_legacy.div(
    town_constrained_legacy[LAUNCH_YEAR_TOWN], axis=0) * 100.0

fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharey=True)
plot_indexed(axes[0], town_indexed_legacy, f"LEGACY: one vintage pair, cap {CCR_CAP_LEGACY}")
plot_indexed(axes[1], town_indexed, f"PRODUCTION: cap {CCR_CAP_PRODUCTION}, shrinkage")
axes[0].set_ylabel(f"indexed population ({LAUNCH_YEAR_TOWN} = 100)")
axes[0].legend(loc="best", fontsize=8, ncol=2)
fig.suptitle("CCR cap sensitivity — same 7 towns, baseline scenario, constrained to county forecast",
             y=1.00)
fig.tight_layout()
plt.show()

end_compare = pd.DataFrame({
    "legacy_end": town_indexed_legacy.loc[SELECTED_TOWNS, END_YEAR_TOWN].round(1),
    "production_end": town_indexed.loc[SELECTED_TOWNS, END_YEAR_TOWN].round(1),
})
end_compare["change_in_endpoint"] = (end_compare["production_end"] - end_compare["legacy_end"]).round(1)
print(f"\\n{END_YEAR_TOWN} indexed values ({LAUNCH_YEAR_TOWN} = 100), selected towns:")
print(end_compare.to_string())
print(f"\\ncounty at {END_YEAR_TOWN}: {county_indexed.loc[END_YEAR_TOWN]:.1f}")
"""),
    # ---------------------------------------------------------------
    md("""
## 6. Per-town summary: launch year → end year, baseline
"""),
    code("""
baseline = town_forecasts[town_forecasts["scenario"] == "baseline"]
totals_baseline = baseline.groupby(["geoid", "geography", "year"])["population"].sum().reset_index()
summary = totals_baseline.pivot_table(index=["geoid", "geography"], columns="year", values="population")
summary["pct_change"] = 100 * (summary[END_YEAR_TOWN] / summary[LAUNCH_YEAR_TOWN] - 1)
summary = summary[[LAUNCH_YEAR_TOWN, END_YEAR_TOWN, "pct_change"]].sort_values("pct_change")
print(f"Town summary {LAUNCH_YEAR_TOWN} → {END_YEAR_TOWN} (baseline scenario):")
print(summary.to_string(float_format=lambda x: f'{x:.1f}'))
"""),
    # ---------------------------------------------------------------
    md("""
## 7. Scenario spread by town
"""),
    code("""
scen_end = (
    town_forecasts[town_forecasts["year"] == END_YEAR_TOWN]
    .groupby(["geoid", "geography", "scenario"])["population"].sum().reset_index()
)
spread = scen_end.pivot_table(index=["geoid", "geography"], columns="scenario", values="population")
spread["range_pct"] = 100 * (spread["high"] - spread["low"]) / spread["baseline"]
print(f"{END_YEAR_TOWN} populations by scenario, per town:")
print(spread.sort_values("baseline", ascending=False)
      .round(0).astype(int, errors="ignore")
      .to_string(float_format=lambda x: f'{x:.0f}'))
"""),
    # ---------------------------------------------------------------
    md("""
## 8. QA assertions
"""),
    code("""
def qa(town_forecasts: pd.DataFrame, county_targets: pd.DataFrame) -> None:
    n_years = len(constraint_years) + 1
    assert len(town_forecasts) == 17 * 3 * n_years * 2 * 18, f"unexpected size {len(town_forecasts)}"
    assert town_forecasts["geoid"].nunique() == 17
    assert sorted(town_forecasts["year"].unique()) == [LAUNCH_YEAR_TOWN] + constraint_years
    assert (town_forecasts["population"].astype(float) >= 0).all()
    assert not town_forecasts.duplicated(["geoid", "year", "scenario", "sex", "age_band_start"]).any()
    # Every forecast year, every scenario: towns sum to the county forecast.
    for scen in SCENARIOS:
        for year in [LAUNCH_YEAR_TOWN] + constraint_years:
            town_sum = float(town_forecasts[(town_forecasts["scenario"] == scen)
                                            & (town_forecasts["year"] == year)]["population"].sum())
            target = float(county_targets[(county_targets["scenario"] == scen)
                                          & (county_targets["year"] == year)]["population"].iloc[0])
            assert abs(town_sum - target) / target < 1e-9, \
                f"constraint violated for {scen}/{year}: {town_sum} vs {target}"
    # Launch year: every town equals its published total, in every scenario.
    published = pep_towns[pep_towns["year"] == LAUNCH_YEAR_TOWN].set_index("geoid")["population"].astype(float)
    at_launch = (town_forecasts[town_forecasts["year"] == LAUNCH_YEAR_TOWN]
                 .groupby(["scenario", "geoid"])["population"].sum().astype(float))
    for scen in SCENARIOS:
        assert np.allclose(at_launch.loc[scen].reindex(published.index), published, atol=1e-4), \
            f"launch-year town totals miss the published totals ({scen})"
    print("OK — all QA checks pass.")

check_town_launch_foots(town_launch, parent_agesex)
assert set(town_launch["value_status"]) == {"estimated"}
qa(town_forecasts, wash_county)
"""),
    # ---------------------------------------------------------------
    md("""
## 9. Save
"""),
    code("""
out_path = DATA_INTERIM / "town_forecasts.parquet"
town_forecasts.to_parquet(out_path, index=False)
print(f"wrote {out_path}  ({len(town_forecasts):,} rows)")
for name, frame in (("town_launch_population", town_launch), ("town_launch_summary", launch_tbl)):
    path = DATA_INTERIM / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    print(f"wrote {path}  ({len(frame):,} rows)")
"""),
    # ---------------------------------------------------------------
    md("""
## Notes and caveats

- **Launch-year town totals are published; launch-year town age × sex
  is estimated.** Each town's total is the Census Bureau's estimate, and
  the towns sum to the county's published age × sex population. How a
  town's total splits by age and sex is ours: an ACS structure centered
  three years earlier, blended toward the county, aged forward, and
  fitted. Against the 2020 Census this approach put about 6% of a town's
  population in the wrong sex × age cell (Notebook 13 §7).
- **State prisoners are set aside.** The town model runs on residents;
  Fort Ann's state prison population is added back at its launch-year
  level in every forecast year, matching the county forecast
  (Notebook 08 §1a). A further closure or a reopening would move Fort
  Ann and the county one-for-one.
- **Town-level projections are for insight, not prediction.** After the
  launch year, Hamilton-Perry extrapolates ACS-based cohort change
  ratios for 25 years. The county-level total comes from the
  cohort-component engine (Notebook 08); we trust that. The town-level
  disaggregation is best read as a directional answer to "which parts
  of the county are growing or declining."
- **CCR cap** is set tight at (0.85, 1.20) per 5-year step to limit
  noise amplification (§5c shows the wide-cap comparison).
- **5-year cadence** is built into Hamilton-Perry — town projections
  exist at the launch year and every fifth year after it. §5b
  interpolates between endpoints linearly with annual rescaling to the
  county total.
- **Constant CCRs** assume the cohort dynamics observed across the ACS
  vintages persist through the horizon.
- **CWR is held constant** — the same child-woman ratio throughout the
  horizon. Scenario differences reach the towns only through the IPF
  constraint to the county forecast.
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
