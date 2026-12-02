# Project changelog

Chronological record of what the project has actually done — methodology
changes, data refreshes, fixes, and major refactors. **This is the
canonical "current state" reference.** `docs/planning.md` retains the
historical phase narrative; this file is what you read to see what's
been built recently and what's currently in motion.

Each entry: date, branch, one-line summary, plus a short bullet list of
the substantive changes. Entries are newest first.

---

## 2026-12-02 — `feat/deaths-calibration` (merged 2026-12-02, pull requests #40 and #41)

**Changes the production forecast.** Closes issue #29: the county
engine's implied deaths ran about 20% below published deaths for
Washington County.

**Cause.** Every county used the NY State survival schedule, and
Washington a USALEEP-adjusted schedule that implied death rates 5%
below the state's. Washington's published deaths for 2023-2025 are 16%
above what the state schedule implies. The residual method recorded the
missing deaths as out-migration, so the forecast had too few deaths and
too much out-migration.

**Fix.** `popfc.models.mortality.calibrate_survival_to_deaths` keeps
the state's age pattern and finds one scale `k` per county so that
survival `S(x) ** k` reproduces the county's published deaths. Across
the 62 counties `k` runs from 0.61 (New York County) to 1.29
(Montgomery). Notebook 07 §2b does it twice:

- for measuring migration, `k` matches deaths over the 20-year window;
- for the forecast, `k` matches deaths of 2023-2025.

| County | k, 2006-2025 | k, 2023-2025 | Published deaths a year, 2023-2025 | Forecast deaths, 2026 |
|---|---|---|---|---|
| Washington | 1.083 | 1.161 | 777 | 786 |
| Saratoga | 0.911 | 0.871 | 2,183 | 2,335 |
| Warren | 0.996 | 0.929 | 755 | 804 |
| Rensselaer | 1.093 | 1.086 | 1,655 | 1,707 |
| Essex | 0.988 | 1.056 | 506 | 524 |
| Columbia | 0.966 | 0.873 | 708 | 751 |

**A choice inside the fix (the user confirmed two schedules on 2026-12-02).** The issue proposed one schedule for both
uses. That makes the forecast's deaths right at launch, and leaves its
total where the cohort method puts it (deaths and migration offset).
We use two schedules instead: migration measured against the deaths
that happened over the window, and the forecast run at today's death
rates. A county whose death rates have moved from their 20-year average
then shows the move. For Washington the recent rates are about 7%
higher, worth about 600 people in 2050. Notebook 08 §5c reports both.
The back-test has not scored the difference.

**Results, 2050 population.**

| County | 2025 | Baseline | Change | Low | High | Baseline before | One schedule for both uses |
|---|---|---|---|---|---|---|---|
| Washington | 59,353 | 49,142 | −17.2% | 43,962 | 54,935 | 50,209 | 49,767 |
| Saratoga | 241,343 | 235,376 | −2.5% | 214,844 | 255,758 | 233,653 | 233,678 |
| Warren | 65,020 | 53,495 | −17.7% | 49,412 | 57,655 | 52,745 | 52,748 |
| Rensselaer | 160,510 | 142,769 | −11.1% | 123,902 | 155,925 | 142,655 | 142,644 |
| Essex | 36,438 | 26,102 | −28.4% | 22,361 | 28,667 | 26,474 | 26,473 |
| Columbia | 60,168 | 46,645 | −22.5% | 43,125 | 53,776 | 45,680 | 45,684 |

Washington's change from 50,209 has two parts: removing the
USALEEP-adjusted schedule (−442, to 49,767) and forecasting at today's
death rates (−625, to 49,142). For the other five counties "one schedule
for both uses" is within 30 people of the earlier baseline, as it
should be.

**Washington baseline, 2026-2050.** Births 11,696; deaths 22,107
(was 19,442); domestic migration −325 (was −1,929); international
+525. Nearly all of the projected decline is deaths exceeding births.
Washington's measured domestic migration over 2006-2025 is now a net
loss of about 20 a year (was 68). Path: 59,353 (2025), 57,869 (2030),
55,986 (2035), 53,854 (2040), 49,142 (2050).

**Domestic scenario stretches for Washington** (people a year on the
2025 household population): 20-year average −20; worst −166
(2012-2016); best +147 (2006-2010).

**Towns.** Rerun; they sum to the county in every year and scenario.
Baseline 2025 to 2050: 16 towns fall between 10% (Fort Edward) and 28%
(Easton); Whitehall rises 8% (issue #36).

**Things a reader should know.**

- Washington's death rates relative to the state schedule stepped up
  after 2020: `k` by single year was 0.94 to 1.09 over 2011-2019 and
  1.15 to 1.26 over 2021-2025. Several other upstate counties show the
  same step, and downstate counties the reverse. The published death
  counts are firm. The scale also depends on the population estimates
  at the oldest ages, which changed base at 2020.
- Death rates are held at their 2023-2025 level to 2050. No improvement
  is assumed.
- Found on the way, not fixed here: `launch_components.parquet` reports
  the year ending July 1, 2020 from Vintage 2025, which covers April to
  June 2020 only (Washington: 164 deaths, labeled `observed`). The
  forecast does not use that value. Issue #39.

**Also.** `popfc.data.census.full_year_components`;
`build_windowed_migration_rates` and `residual_migration_by_year`
accept one schedule per county (`state_geoid=None`); new interim files
`survival_rates_county.parquet`, `mortality_calibration.parquet`; two
more variants in `net_migration_rates_alternatives.parquet`; final
export `mortality_calibration.csv`; charts
`mortality_scale_by_county.png`, `mortality_deaths_check.png`,
`forecast_deaths_check.png`; the indexed six-county chart has minor
grid lines every 5 points; Notebook 14's consistency check allows 4%.

**Verification.** 286 tests pass (6 new). The full pipeline
(`make run-all`, Notebooks 01-10) ran clean, and Notebooks 11-14 were
rerun.

---

## 2026-12-02 — `refactor/remove-rate-decomposition` (merged 2026-12-02, pull requests #37 and #38)

**Removes unused code. Forecasts are unchanged.** With the user's
go-ahead we deleted the Batch 4b rate decomposition, which the
migration split (entry below) replaced:

- `popfc.models.migration`: `decompose_net_migration`,
  `b07001_age_component_shape`, `expand_age_shape_to_single_year`, and
  their helpers and column lists.
- `popfc.models.cohort_component`: the engine's component mode
  (`net_mig_components`, `net_mig_dom_multiplier`,
  `net_mig_int_multiplier`).
- 15 tests of that code.

Kept: the ACS B07001 loader and downloads; `build_net_migration_rates`
(Notebook 13 and the back-test tests use it);
`historical_reference_periods` (unused by the notebooks since the
migration split, but not part of the decomposition).

**Verification.** 280 tests pass. The full pipeline (`make run-all`,
Notebooks 01-10) ran clean, and `county_forecasts.parquet` and
`town_forecasts.parquet` are identical, cell for cell, to their values
before the removal. Notebooks 13 and 14 rerun clean.

The stale files `data_interim/net_migration_components.parquet` and
`data_interim/county_forecasts_components.parquet` may still sit in a
working copy from an earlier run; nothing reads or writes them.

---

## 2026-12-02 — `feat/migration-window` (merged 2026-12-02, pull requests #34 and #35)

**Changes the production forecast.** Migration now has two parts:
domestic migration as rates measured over 20 years, and international
migration as a number of people a year that we state as an assumption.

**Why.** Two problems with one net rate over 2020-2025:

- The back-test (entry below) found a five-year window the least
  accurate of four at ten years.
- Those five years include the 2022-2024 surge in international
  migration (US net 2.7 million in the year ending July 2024). The
  Census Bureau estimates 1.26 million for 2025 and projects about
  321,000 for 2026. The user's concern: for international migration the
  recent past says more about the next ten years than any long average.
  A longer window alone would still carry forward an average level
  that policy has since changed.

**Domestic migration.** `build_windowed_migration_rates` pools the 20
year-pairs before the launch year (2005-06 through 2024-25) and takes
international migrants out of each cohort before measuring. Population
is the household population (state prisoners set aside; the 2005-2007
prison count is held at the 2008 DOCCS count).

**International migration.**

- History 2001-2025 for every NY county and the US
  (`build_international_history`): Vintage 2009 for 2001-2009, Vintage
  2020 for 2011-2020, Vintage 2025 for 2021-2025, and 2010 estimated
  (labeled) because no vintage covers that full year.
- Age and sex pattern: national, from the Census Bureau's 2023 National
  Population Projections, 2026-2035.
- Forecast: national level × the county's share of the national total
  over 2011-2025. The engine adds the people after aging
  (`project_one_county(..., international=...)`).

**Scenarios** (the user confirmed these on 2026-12-02, along with the
international path after 2035 and the 2011-2025 share years):

| Scenario | Fertility | Domestic migration | US net international migration |
|---|---|---|---|
| low | −15% | county's worst five-year stretch of the 20 | none |
| baseline | as measured | 20-year average | 321,000 for 2026-2035, then a straight line to the Census 2023 projection by 2040 |
| high | +15% | county's best five-year stretch of the 20 | Census 2023 projection from 2026 (about 865,000 to 940,000) |

**Washington County, people a year.** History: 20-year average net
migration −40 (international +29, domestic −69); last five years net
+65 (international +83, domestic −18). Assumed: domestic −68 baseline,
−212 low (2012-2016), +105 high (2006-2010), on the 2025 household
population; international 11 for 2026-2035 rising to 30 by 2040
(baseline), 29 to 31 (high), 0 (low).

**Results, 2050 population.**

| County | 2025 | Baseline | Change | Low | High | Baseline before this change |
|---|---|---|---|---|---|---|
| Washington | 59,353 | 50,209 | −15.4% | 44,986 | 56,203 | 54,224 |
| Saratoga | 241,343 | 233,653 | −3.2% | 212,680 | 254,167 | |
| Warren | 65,020 | 52,745 | −18.9% | 48,689 | 56,876 | |
| Rensselaer | 160,510 | 142,655 | −11.1% | 123,668 | 156,016 | |
| Essex | 36,438 | 26,474 | −27.3% | 22,692 | 29,069 | |
| Columbia | 60,168 | 45,680 | −24.1% | 42,182 | 52,720 | |

Washington baseline path: 59,353 (2025), 58,259 (2030), 56,675 (2035),
54,750 (2040), 50,209 (2050). Components 2026-2050: births 11,701,
deaths 19,442, domestic migration −1,929, international +525.

**One assumption changed at a time** (Washington, 2050, difference from
the baseline of 50,209; Notebook 08 §5c):

| Change | 2050 | Difference |
|---|---|---|
| Previous method (five-year window, international left in) | 54,224 | +4,015 |
| 20-year window, international left in | 50,336 | +127 |
| International: none | 49,551 | −658 |
| International: 321,000 US level held to 2050 | 49,901 | −308 |
| International: Census 2023 projection from 2026 | 50,531 | +322 |
| Domestic: worst five years | 47,268 | −2,940 |
| Domestic: best five years | 53,950 | +3,742 |
| Fertility 15% lower | 48,451 | −1,758 |
| Fertility 15% higher | 51,977 | +1,769 |

The window length accounts for nearly all of the fall from 54,224.
For Washington the international assumption moves 2050 by a few
hundred people either way; domestic migration is the large uncertainty.

**Towns.** Rerun against the new county forecast; the 17 towns sum to
the county in every year and scenario. Baseline 2025 to 2050: 16 towns
fall between 8% (Fort Edward) and 26% (Easton); Whitehall rises 10%
against a flat history, which comes from the town model's cohort
ratios for Whitehall and predates this change. Notebook 09 §5a is a new
chart of every town with history joined to forecast. Notebook 08 §4c is
a new chart of the six counties indexed to 2025 = 100 on one scale
(`notebooks/figures/forecast_cohort_counties_indexed.png`).

**Things a reader should know.**

- The baseline bends down at the launch year. Washington's household
  population fell about 110 a year over 2019-2025; the baseline falls
  about 220 a year over 2025-2030, because it assumes 20-year-average
  domestic migration (−68 a year against −18 in the last five) and 11
  international migrants a year (against 83).
- County international figures are the Census Bureau's allocation of a
  national estimate, not counts. Washington's share of the national
  total was about three times higher in 2023-2025 than in 2011-2019;
  the forecast uses the 2011-2025 share. At a US level of 321,000 the
  share years matter little: 5 a year (2011-2019 share), 11 (2011-2025,
  used), 16 (2021-2025), 33 (2025 alone).
- 321,000 is a Census Bureau projection (January 2026), not an
  estimate. Vintage 2026 arrives in spring 2027.
- The back-test has not scored the split method; it scored window
  lengths with international migration left in.

**Fixed along the way.** Notebook 08's components-of-change table paired
the flows of year t to t+1 with the population change of t−1 to t.
Flows now carry year t+1.

**No longer used.** Notebooks 07 and 08 do not call the Batch 4b rate
decomposition (`decompose_net_migration`, the engine's component mode)
or write `net_migration_components.parquet` and
`county_forecasts_components.parquet`. The code and its tests were
removed the same day (entry above). Follow-ups are in issue #36.

**New files.** `popfc.models.international`,
`popfc.data.census_projections`, `load_pep_2000_2009_components`;
interim `international_migration_history.parquet`,
`international_age_pattern.parquet`, `migration_by_year.parquet`,
`net_migration_rates_alternatives.parquet`,
`international_migration_assumptions.parquet`,
`county_forecasts_sensitivity.parquet`; final
`international_migration_assumptions.csv`,
`county_forecast_sensitivity.csv`; raw
`data_raw/census/2000-2010/co-est2009-alldata.csv`,
`data_raw/census/projections/np2023_d4_mid.csv` (both in
`MANIFEST.toml` and the download registry).

**Verification.** 295 tests pass (16 new). The full pipeline
(`make run-all`, Notebooks 01-10) ran clean, and Notebooks 11-14 were
rerun. Notebook 14 checked that its five-year forecast lands near the
production baseline; it now checks the 20-year pooled forecast (50,019
against 50,209).

---

## 2026-12-01 — `feat/county-backtest` (merged 2026-12-02, pull requests #32 and #33)

**Adds a back-test of the county method. Production forecasts are
unchanged.** The question behind it: the baseline carries forward
migration measured over 2020-2025 alone, which for Washington County is
the best five years since 2010. Is five years the right basis for a
25-year forecast?

**New data.**

- `popfc.data.nchs_bridged`: county population by sex and single year
  of age, July 1 of 1990-2020, every NY county, from the NCHS
  bridged-race national files. The loader's reading of the fixed-width
  layout matches the Washington export the project already had in all
  5,332 cells, and matches Census county totals for all 62 counties,
  2000-2020. The files are 135 MB and stay out of git.
- `popfc.data.census.load_cc_intercensal_agesex`: the Census Bureau's
  2010-2019 intercensal county estimates by sex and 5-year age group.
- `data_interim/county_agesex_history.parquet` (Notebook 14 §1): one
  series, 1990-2025. The 2010-2019 single-year ages were never revised
  after the 2020 census, so Notebook 14 fits them to the intercensal
  age groups and labels them `controlled`. The fit typically moves an
  age group by 3% and by more than 9% for one group in ten.

**New code.** `popfc.backtest`: the production arithmetic on arrays
(tested against `project_one_county` to rounding error), a runner that
launches from every year 1995-2024 with any set of methods, naive
benchmarks, and error summaries. Notebook 14 runs it and writes eight
figures to `notebooks/figures/backtest_*.png`.

**Findings** (62 counties, launch years 2010-2020, error of the total
population).

| Migration window | Mean absolute error at 5 years | at 10 years | at 15 years |
|---|---|---|---|
| 5 years (production) | 1.7% | 3.7% | 4.4% |
| 10 years | 1.8% | 3.1% | 4.5% |
| 15 years | 1.6% | 2.9% | 3.9% |
| 20 years | 1.6% | 3.0% | 4.4% |
| No change from launch | 2.2% | 3.8% | 5.2% |

- **A five-year window is as good as any at five years and the worst of
  the four at ten.** Fifteen and twenty years do best and cannot be
  told apart. The 20-year window is closer than the 5-year window at
  ten years in 41 of 62 counties. The 15-year column rests on one
  launch year.
- **Pooled rates are a small, consistent gain.** A cohort's summed end
  population over its summed start population beats the average of
  yearly ratios at every window (20-year window at ten years: 2.8%
  against 3.0%) and removes most of the upward lean. Averaging ratios
  of small numbers leans high.
- **The method's strength is age structure.** At ten years about 3% of
  people are in the wrong sex × age group, against 8% for holding the
  age structure fixed. On the total it beats "no change" modestly for
  launches since 2010 and not at all over 2000-2020.
- **Setting prisoners aside did not improve past accuracy.** The state
  prison population fell from 62,600 (2008) to 32,400 (2025), year
  after year. Leaving prisoners in carried that decline forward, which
  happened to be right; holding them flat missed it (28 prison
  counties, 15-year window, ten years: 3.4% against 3.1%). The
  set-aside stays, because Washington's remaining 640 prisoners cannot
  fall by 300 a year for 25 years, but the prison level is best treated
  as an explicit scenario.
- **Institutions drive the worst misses**: Franklin, Seneca, Greene
  (prisons), Jefferson (Fort Drum).
- **How far off to expect to be** (counties of 20,000-150,000, 20-year
  pooled window): half of ten-year forecasts landed within 1.9% and 80%
  within 4.0%; at 15 years, 2.9% and 5.7%.

**Washington County.** Its migration runs in stretches of about a
decade: −172 a year (1991-2002), +181 (2003-2010), −171 (2011-2020),
+65 (2021-2025). A five-year window sees one stretch. Back-test
forecasts of 2025 launched in 2005 and 2010 with the five-year window
were about 67,000 against a published 59,353.

| From a 2025 launch | 2050 | Change |
|---|---|---|
| Production baseline (Notebook 08) | 54,224 | −8.6% |
| Back-test engine, 5-year window | 53,927 | −9.1% |
| 10-year window | 50,544 | −14.8% |
| 15-year window | 49,308 | −16.9% |
| 20-year window | 50,978 | −14.1% |
| 20-year window, pooled | 50,019 | −15.7% |
| No migration | 50,977 | −14.1% |

**Decision pending (the owner's).** Whether the production baseline
moves to a longer window. Recommendation on file: 20 years, pooled.

**Limits.** The test uses today's revised history, not what a
forecaster had at the time. Launch years overlap and counties share
statewide shocks, so the evidence is thinner than the forecast count
suggests. A 20-year window can be tested only from 2010. Before 2008
the prison population is held at its 2008 level.

**Tests:** 279 pass (16 new). `data_raw/MANIFEST.toml` regenerated (136
files).

---

## 2026-12-01 — Merges to `main` now go through GitHub pull requests

`CLAUDE.md` rule 4 changed (pull request #31): every merge to `main` is
a pull request merged on GitHub with a merge commit; code and docs go
in separate pull requests; each description states what was run. The
four fully merged feature branches were deleted.

---

## 2026-12-01 — `feat/household-migration` (merged to main 2026-12-01)

Branches from `feat/town-launch-2025`. **Changes the county forecast
and the town forecasts.**

**The problem.** The user asked how the town forecasts look. Sixteen of
17 towns bent downward at 2025: the 16 towns other than Fort Ann lost
0.1% a year from 2020 to 2025, and the forecast had 15 of them losing
0.3% to 1.1% a year from 2025 on. The cause was in the county forecast.
Great Meadow Correctional Facility (Fort Ann) emptied between 2022 and
late 2024; the county's state prison population fell from 2,156 (2020)
to 640 (2025), which is nearly all of the fall in its group-quarters
estimate (2,938 to 1,494). Notebook 07 averages residual-method
migration over 2020-2025, so it read the drawdown as about 300 men a
year moving away, and the baseline repeated that every year to 2050.

**The fix: treat state prisoners as a special population.**

- **Data.** `popfc.data.nysdoccs` loads the state's count of people
  under custody on March 31 of each year since 2008, by facility, sex,
  and age (data.ny.gov `55zc-sp6m`), and assigns each facility to its
  county. Checked against the 2020 Census count of adult correctional
  group quarters by county (Washington 2,156 against 2,193; Columbia
  101 against 101). Notebook 04 §7b writes `special_population.parquet`.
- **`popfc.special_pop`.** Subtract the special population from a
  population by age and sex; add it back at a fixed level; remove its
  year-to-year change from published migration components.
- **Notebook 07.** Migration rates are measured on the population
  without state prisoners. Published `domestic_mig` and `net_mig` have
  the change in the prison population removed before the
  domestic/international split.
- **Notebook 08.** The engine projects the population without
  prisoners and adds the launch-year prison population back, by age and
  sex, in every forecast year. Scenario reference windows use the same
  basis.
- **Notebook 09.** Fort Ann's prisoners are taken out of the ACS
  structure and the ACS history before blending, ageing, and cohort
  change ratios; held out of the launch fit; and added back.
  `build_town_launch_population` takes `special=` and records
  `special_population` per row.

**Results, Washington County.**

| | Before | After |
|---|---|---|
| Implied net migrants a year, men | −212 | +81 |
| Implied net migrants a year, women | −10 | −10 |
| Baseline 2050 | 48,298 (−18.6%) | 54,224 (−8.6%) |
| Low / high 2050 | 43,966 / 52,172 | 43,690 / 56,155 |
| Baseline decline, % a year, 2025-2040 | −0.72 | −0.25 |

The five comparison counties barely move (Essex and Columbia have small
state prisons; the other three have none).

**Results, towns (baseline 2025 → 2050).** Sixteen towns decline, from
Easton (−21%) to Fort Edward (−1%); Whitehall grows 19%. Fort Ann is
−9% (was −23%). The systematic bend at 2025 is gone: the county's first
five forecast years run −0.13% a year, against −0.10% a year for the 16
non-prison towns over 2020-2025.

**Audit (Notebook 13 §7, 2017 → 2020 Census).** Setting prisoners aside
cuts Fort Ann's share of population in the wrong sex × age cell from
13.5% to 4.2%, and all 17 towns from 7.2% to 6.3%.

**What to know about the new baseline.**

- It rests on 2020-2025 migration, which for Washington is the best
  five-year window since 2010 once the prison change is removed
  (+0.31% a year; the 2012-2016 window was −0.42%). So the high scenario
  differs from the baseline only by fertility, and the baseline sits
  near the top of the range. The low scenario uses the 2012-2016 window.
- It holds Washington Correctional Facility at 640 people.
- Whitehall's growth has a real basis (it was the youngest town in the
  2020 Census, 26% under 20, and the only town whose share of children
  rose from 2010), but +19% with a third of the town under 20 by 2050
  is probably too strong.

**Issues.** #27 addressed. New: #29 (the engine's implied deaths run
about 20% below published deaths; the offsetting error sits in
migration at older ages) and #30 (special-population follow-ups:
timing, jails and federal prisons, towns outside Washington County).

**Tests:** 263 pass (14 new). `data_raw/MANIFEST.toml` regenerated (128
files).

---

## 2026-11-30 — `feat/town-launch-2025` (merged to main 2026-12-01)

> The town results and the Fort Ann weakness described in this entry
> were superseded the next day by `feat/household-migration` (above).

The **town forecast now launches from 2025**, the latest year with a
published total for every town, and runs to 2050 (was 2022 → 2047).
The earlier plan to "rerun towns when ACS 2021-2025 lands" was wrong:
that ACS will be centered on 2023 and never reaches the launch year.
The Census Bureau publishes town totals every year (through 2025 in
`sub-est2025.csv`); only the town age × sex detail stops at the ACS
center year, 2022.

**New module `popfc.launch_towns`:**

- `build_town_launch_population()` — starts from the ACS 2020-2024
  structure (centered 2022), moves it three fifths of the way to the
  town model's 2027 projection, then fits all towns together (two-way
  IPF) so each town sums to its published 2025 total and the 17 towns
  sum to the county's published 2025 age × sex population. Every value
  is `estimated` and carries its pre-fit value, control total, and
  sources. A town whose published total is more than 10% from its
  pre-fit total gets a caution in `notes`.
- `town_launch_summary()`, `check_town_launch_foots()`.

**New in `popfc.models.hamilton_perry`:**
`shrink_structure_toward_parent()` (blend a town's age × sex shares
toward the county's, `w = P / (P + K)`) and
`single_year_to_five_year_bands()`.

**Method change beyond the launch rule (flagged to the user):** the
base structure is blended toward the county structure with `K = 8000`
before ageing. This was not in the approved plan; the 2020 Census
back-test showed it matters. Set `STRUCTURE_SHRINK_K = 0` in Notebook 09
to turn it off.

**Data:** decennial 2010 and 2020 town age × sex counts (table P12)
for every NY county subdivision: `download_decennial_subcounty_agesex`,
`load_decennial_subcounty_agesex`,
`data_interim/subcounty_decennial_agesex.parquet` (sums equal the
published town totals for all 2,046 town-years).

**Audit (Notebook 13 §7), share of population in the wrong sex × age
cell.** Test A: Washington's towns, ACS centered 2017 → 2020 Census,
built the way Notebook 09 builds 2025.

| Candidate | All 17 towns | Worst town |
|---|---|---|
| Production: blended, aged 3 years | 7.2% | 14.0% |
| Blended, not aged | 7.4% | 14.3% |
| Town ACS only, aged 3 years (the approved plan) | 10.3% | 17.9% |
| Town ACS only, not aged | 13.1% | 22.0% |
| County structure only | 7.9% | 23.0% |
| Reference: same-year ACS (2018-2022), town only | 15.2% | 26.3% |

Ageing beats not ageing in 17 of 17 towns; blending beats not blending
in 15 of 17. Test B: about 1,000 NY towns outside New York City, 2010
and 2020 censuses: `K = 8000` beats the town's ACS alone and the county
structure alone in all four tests (towns under 15,000: 12.7% unblended,
7.8% at K = 8000, 9.2% county only).

**Result (baseline, 2025 → 2050):** launch-year town totals equal the
published estimates. 16 of 17 towns decline, from Easton (−30%) to Fort
Edward (−10%); Whitehall grows (+9%). The blend changes some towns a
lot: without it Whitehall is +26%, Dresden −50%, Jackson −34%, Putnam
−37% (with it: +9%, −29%, −20%, −26%). County forecasts are unchanged.

**Known weaknesses, filed as issues:**

- **#27 — prison towns.** Fort Ann's published total fell from 5,530
  (2022) to 4,247 (2025) when a state prison closed. The fit spreads
  that loss across all of Fort Ann's ages; it belonged to working-age
  men. The blend also hurts Fort Ann (13.5% vs 8.1% in Test A). Fort
  Ann's total is published; its age × sex split is the least reliable.
- **#28 — the CCR cap floors survival at the oldest ages.** Pre-existing.
  The town model keeps too many people 85+ alive; the county constraint
  removes them again in every town, so forecasts are close to
  unaffected, but pre-fit values at 85+ are overstated by about 50%.

**Pipeline:** Notebook 09 rewritten around `launch_and_project` and
`constrain_to_county`; writes `town_launch_population` and
`town_launch_summary`; asserts every town equals its published total at
launch. Notebooks 10 and 12 read town years from the data. Two town
launch CSVs join `data_final/`. `data_raw/MANIFEST.toml` regenerated
(127 files).

**Tests:** 249 pass (17 new).

**Not done:** the four yearly-table CSVs from the parked
`feat/yearly-component-tables` branch still predate all of this.

---

## 2026-11-30 — `feat/component-fill` (merged to main `9c2eba3`)

County **components of change** (births, deaths, migration) now run
through the launch year for every county, each value labeled, and the
pipeline fills a missing year instead of stopping. This completes the
county half of the standing goal ("fill in components with estimates if
needed"); the user confirmed on 2026-11-30 that the goal meant county
components, not town components.

**New in `popfc.launch`:**

- `build_component_history()` — published Census PEP values pass
  through as `observed`. For any later year up to the launch year:
  population change is the difference of two published totals
  (`controlled`); births and deaths carry the last value forward; net
  migration is population change minus natural change, so the
  components add up to the published totals; international migration
  carries forward and domestic is the remainder (all `estimated`). Each
  filled row has a plain-language `notes` account.
- `check_component_identities()` — births − deaths = natural change;
  domestic + international = net; natural + net + residual = change.
- `expected_event_indices()` — supports the tested alternative
  `adjust_for_age_structure=True` (off by default; see below).

**Pipeline:** Notebook 08 builds the history, writes
`launch_components.parquet`, plots Washington's components (hollow
markers = filled by us), and feeds the history to the migration
reference windows. It no longer stops when a Census PEP component is
missing. `data_final/launch_components.csv` covers the cohort counties.

**Under Vintage 2025 nothing is filled:** all 62 counties are
`observed` at 2025, and every forecast file is byte-identical to the
`feat/launch-2025` run.

**Audit (Notebook 13 §6):** we hid published values and estimated them,
once in real time (Vintage 2024 inputs → 2025) and once per year for
2022-2025 with Vintage 2025 throughout. Error = sum of |estimate −
published| over 62 counties, as a percent of the sum of |published|.

| Measure, method | Mean of 2022-2025 hold-outs | Real-time 2025 |
|---|---|---|
| Births, carried forward (used) | 2.2% | 3.1% |
| Births, age-adjusted (rejected) | 3.3% | 3.4% |
| Deaths, carried forward (used) | 3.4% | 2.7% |
| Deaths, age-adjusted (rejected) | 5.1% | 4.1% |
| Net migration, footed to the total (used) | 6.5% | 10.0% |
| Net migration, last year's value, no footing | 180% | 174% |
| International migration, carried forward | 88% | 117% |

Footing net migration to the published total is what matters. The
age-structure adjustment loses because birth and death rates fell over
2022-2025, outweighing ageing. The domestic / international split is
weak and labeled so. Washington, real-time 2025 estimate vs published:
births 530 vs 540, deaths 734 vs 773, net migration −265 vs −234.

**Tests:** 232 pass (10 new).

**Not done:** the fill-in does not feed Notebook 05 (ASFR) or Notebook
07 (domestic share window); those use the latest published year. Towns
unchanged.

---

## 2026-11-30 — `feat/launch-2025` (merged to main `6bf9657`)

The forecast now launches from the **latest year with a published
county total (2025)**, footed to that total, with per-value provenance.
Implements the standing goal the user set on 2026-11-30.

**Data:** Census PEP **Vintage 2025 single-year-of-age × sex**
(`cc-est2025-syasex-36.csv`, posted 2026-06-25) is registered,
downloaded, and the default. We verified its YEAR codes 1-7 against
`co-est2025-alldata.csv`: every code matches to the person for all 62
NY counties. `load_census_sya` now picks the code map from the file's
vintage and refuses a vintage with no verified map.

**New module `popfc.launch`:**

- `latest_published_total_year()` — the launch year, read from
  `population_reconciled.parquet`.
- `build_launch_population()` — launch-year age × sex for all 62
  counties. Each row is `observed`, `controlled`, or `estimated` and
  carries the pre-scaling value, scaling factor, control total, and
  source vintages. See `docs/methodology.md` §"Launch year and launch
  population".
- `make_engine_ager()` — ages older detail forward one year with the
  forecast engine when the detail lags the total.
- `launch_summary()`, `check_launch_foots()`, `component_coverage()`.

**Pipeline:** `county_agesex_1990_2024.parquet` is renamed
`county_agesex.parquet`. Notebook 03 adds a detail-vs-total footing
check. Notebook 07 averages five year-pairs (2020-21 through 2024-25),
reads the latest ACS B07001 on disk (2020-2024; it had been pinned to
2019-2023), and ends the domestic/international share window at the
latest component year. Notebook 08 builds the launch population, writes
`launch_population` / `launch_summary` / `launch_component_coverage`,
asserts the launch-year forecast equals the published totals, and stops
if a Census PEP component does not reach the launch year. Notebook 09
uses published county totals for years before the launch year. Notebook
10 reads the launch year from the forecast and its migration narrative
now quotes Vintage 2025 figures. Three launch CSVs join `data_final/`.

**Result (Washington, baseline):** 59,353 in 2025 → 57,544 in 2030 →
53,266 in 2040 → **48,298 in 2050** (−18.6% from 2025). Low 43,966;
high 52,172. The previous 2024-launch run gave 47,991 in 2050. Under
Vintage 2025 all 62 counties are `observed` (detail and totals come
from the same vintage, so no scaling was needed).

| County | 2050 before | 2050 now |
|---|---|---|
| Washington | 47,991 | 48,298 |
| Saratoga | 239,070 | 240,797 |
| Warren | 53,107 | 53,625 |
| Rensselaer | 147,929 | 145,809 |
| Essex | 27,782 | 28,349 |
| Columbia | 44,623 | 46,054 |

**Notebook 13 (`13_launch_fill_audit`, standalone):** tests the
`estimated` path on real data. Vintage 2024 detail aged to 2025 and
footed to the Vintage 2025 total leaves 2.0% of the statewide
population in the wrong age × sex cell (2.2% in Washington), against
2.5% (3.3%) without ageing. The Census Bureau's own revision of the
2024 structure between vintages is 2.0% (1.7%).

**Tests:** 222 pass (15 new: 12 for `popfc.launch`, 3 for the loader).

**Not done in this batch:**

- Towns still launch from 2022 (ACS 2020-2024 midpoint). They rerun
  when ACS 2021-2025 arrives.
- No fill-in estimate exists for a missing county component of change;
  the pipeline stops instead. Nothing needs one under Vintage 2025.
  (Built the same day on `feat/component-fill`; see the entry above.)
- NCHS US life tables 2024 and IRS migration 2023-24 are available but
  not pulled. Neither feeds the baseline forecast.
- `feat/yearly-component-tables` (parked WIP) hard-codes
  `BASE_YEAR = 2024` in `popfc.reporting.yearly_tables`; its four CSVs
  in `data_final/` predate this refresh.

---

## 2026-05-28 — `feat/town-forecast-v3` (in progress)

Implements Notebook-12 audit recommendations #1 and #3 — the town
forecasts the user flagged as untrustworthy now start from
PEP-correct bases and have their noisiest small-area inputs shrunk
toward stable county references.

**New `popfc.models.hamilton_perry` functions:**

- `rescale_base_to_target()` — proportionally scale each town's ACS
  base pyramid so its total matches PEP sub-est 2022 (fixes Hampton
  +33%, Hartford −13% base-year errors). Clips runaway factors and warns.
- `aggregate_history_to_parent()` — build a county-aggregate CCR/CWR
  reference from the same ACS town history (apples-to-apples comparison).
- `population_shrinkage_weights()` — `w = P / (P + k)`, k = 2,000.
- `shrink_ccrs_toward_reference()` / `shrink_cwr_toward_reference()` —
  small-area shrinkage: `x_shrunk = w·x_town + (1−w)·x_reference`.

**Notebook 09**: §1b (PEP base rescale) + §2b (CCR + CWR shrinkage)
feed the v3 production path. §4b rewritten to show v2 → v3 before/after.
The notebook intro + method section updated to describe v3.

**Impact (Washington baseline, 2022 → 2047):**

| Town | v2 | v3 | Why |
|---|---|---|---|
| Whitehall | +36% | **+21.7%** | CCR + CWR shrinkage (its CWR was 0.42 vs county 0.24) |
| Hampton | (base +33% off) | base → PEP 858 | PEP rescale |
| Hartford | (base −13% off) | base → PEP 2,179 | PEP rescale |

Whitehall had been *flat* for 15 years of observed history, so v2's
+36% was unsupported; v3 pulls it into the believable range while
keeping 2/3 of its own signal (w = 0.67 at pop 4,005). County total
unchanged — IPF still exact (town sum = county forecast).

**16 new tests** (`tests/test_hamilton_perry_v3.py`): rescaling
(scale-to-target, shape preservation, clip+warn, passthrough),
history aggregation, shrinkage-weight formula, CCR/CWR shrinkage
(w=0/0.5/1 blends, missing-reference passthrough, small-town pulled
harder). **207 total tests pass.**

Notebook 12 left as the v2-era audit snapshot (it's not in
`make run-all`, which covers 01-10 only; its findings motivated this
branch and the v2→v3 story lives in Notebook 09 §4b).

**Deferred**: Notebook-12 recommendation #2 (extend IPF to county
age × sex row marginals, not just totals) — the remaining structural
improvement for town forecasts.

---

## 2026-05-27 — `feat/town-forecast-audit` (in progress)

Read-only diagnostic notebook (`notebooks/12_town_forecast_audit.ipynb`)
that surfaces what specifically is unreliable about the
Hamilton-Perry town forecasts and what would help. The user flagged
after Batch 6 that "town forecasts can't be trusted yet" — this
audit makes that concrete.

**What's working** (verified by the audit):

- IPF column constraint: town sums match county forecast to 0.0%
  across every (year, scenario) — floating-point precision.
- Multi-vintage CCR averaging (Batch 6) significantly tamed the
  worst v1 wildness (Hampton +188% → -9.4%).

**What the audit shows is broken:**

- **Whitehall's +36% baseline forecast is unsupported by history.**
  PEP/ACS show Whitehall stable at ~4,000 for 15+ years (3,953-4,046
  observed range). The forecast extrapolates +1.23%/yr out of an
  observed +0.03%/yr. A large 30-34 cohort in the ACS 2018-2022
  pyramid drives cohort-aging math; almost certainly an ACS
  sampling artifact, not a demographic regime change.
- **Hampton's 2022 ACS base is 33% above PEP** (ACS 1,145 vs PEP
  858). Hartford is -13% off. The engine feeds raw ACS midpoints
  to Hamilton-Perry, so these towns project from a wrong base.
- **All 17 towns have median CCR coefficient of variation > 0.20
  across the 10 vintage pairs.** Three exceed 0.50 (Putnam, Dresden,
  White Creek) — small-town ACS sampling noise dominates signal.

**Recommended next steps** (ranked by payoff in the notebook's §7):

1. Rescale engine base year to PEP sub-est totals (small, removes
   Hampton/Hartford base-year errors).
2. Extend IPF to constrain county age × sex marginals, not just
   totals (mid-effort; addresses Whitehall-style cohort-aging
   artifacts).
3. Bayesian shrinkage of town CCRs toward county CCRs (small-area
   estimation method; reduces variance from sampling noise).
4. NYSDOH sub-county vital statistics — not currently published
   by NYSDOH at MCD level, so not actionable without a new source.

No code changes, no production forecasts altered. The notebook
formalizes the "we can't trust these yet" claim into specific
quantitative findings.

---

## 2026-05-27 — `feat/nysdoh-vital-county` (in progress)

Closes [issue #2](https://github.com/donboyd5/popfc/issues/2). Pulls
NYSDOH vital statistics (births + deaths) via Socrata, adds a
cross-source audit panel to Notebook 02, and extends
`county_components.parquet` with `source='nysdoh_vital'` rows.

**New code** in `popfc.data.nysdoh_vital`:

- `load_nysdoh_births()` — pulls `i7yg-w5rg` (Live Births by Mother's
  Age and Resident County, 2008+). Returns `totals` (county-year
  totals in `COMPONENTS_LONG_COLUMNS`) and `by_mother_age` (full
  detail). Uses the API's published `Total` row, not summed detail.
- `load_nysdoh_deaths()` — pulls `xit9-mprv` (Deaths by Resident
  County, Region, Age-Group, 2003+). Same shape.
- Caches raw API responses under `data_raw/nysdoh/api/` keyed by
  the dataset's data-publication date (from Socrata `rowsUpdatedAt`).
  UTC date used for cross-machine determinism.
- Vintage tag format: `nysdoh_vital_YYYYMMDD`.
- Supports `NYSDOH_SOCRATA_APP_TOKEN` env var for higher rate limits
  (anonymous queries also work — datasets are small enough).

**Notebook 02 §4c** — cross-source audit comparing NYSDOH vs PEP
births and deaths for every county-year intersection. Reports
distribution of % differences, scatter (1:1 line + cohort highlight),
and Washington time-series side-by-side. Section §5 now saves the
combined PEP + NYSDOH frame to `county_components.parquet`
(14,742 PEP rows + 2,170 NYSDOH rows = 16,912 total).

**Headline finding**: PEP's 2020 county births/deaths rows are
**fragmentary base-year transition values**, not full-year counts.
Washington 2020:

| Source | 2020 births | 2020 deaths |
|---|---|---|
| PEP | 142 | 164 |
| NYSDOH | 532 | 765 |

Pre-2020 and post-2021 the two sources agree to ±5%. The 2020 gap
was previously invisible because PEP was self-checking. Downstream
code that uses `births` and `deaths` from `comp_pep_res` should
treat 2020 as a data gap.

**Notebook 11** updated to filter to `source='census_pep'` in its
town-level component allocator, so the new NYSDOH rows don't
double-count through the population-share merge.

**QA invariants** updated: uniqueness now keyed on
`(geoid, year, measure, source)` to allow the deliberate dual-source
coverage. The original PEP-only uniqueness invariant is checked
separately.

**9 new tests** for the Socrata fetch + parse, cache round-trip,
vintage formatting, aggregate-row handling, and a live-data smoke
check that runs when a prior cache is present. **191 total tests pass.**
Forecasts unchanged at baseline.

---

## 2026-05-27 — `feat/migration-decomposition-engine` (in progress)

Batch 4b: closes the queued "biggest remaining piece" by decomposing
each per-cell net migration rate into domestic + international
components and extending the cohort-component engine to accept separate
per-component scenario knobs.

**Data integration**:

- **PEP V2025** publishes county-year `domestic_mig` and
  `international_mig` separately — these provide the county-level
  *signed* domestic share `p_dom_county = sum(dom) / (sum(dom) + sum(int))`
  averaged over 2019-2024. The factor is *signed* (can fall outside
  [0, 1] when components offset each other — e.g., Washington's
  `p_dom = +1.60`, Essex's `-3.92`, Columbia's `+13.74`).
- **ACS B07001** (Geographical Mobility by Age, 5-year 2019-2023) pulled
  via the existing ACS infrastructure. State-aggregate `f_dom(age)`
  varies modestly (0.81 at age 5-17 → 0.91 at age 18-19, with most
  ages 0.83-0.87), providing a mild age tilt to the per-cell
  decomposition.

**New code** in `popfc.models.migration`:

- `b07001_age_component_shape(b07001_long, state_filter=...)` — parses
  the 96-variable B07001 long frame and returns a per-band
  domestic / international / f_dom DataFrame.
- `expand_age_shape_to_single_year(shape_band, top_code_age=85)` —
  expands band-level shape to single-year ages (uniform within band).
- `decompose_net_migration(net_mig, pep_components, age_shape_single_year=None, ...)`
  — produces a NET_MIGRATION_COMPONENTS frame: per (geoid, sex, age)
  cell with `m_total_rate`, `m_dom_rate`, `m_int_rate`,
  `p_dom_county`, `p_dom_age_effective`. Cell-sum identity
  `m_dom + m_int = m_total` is exact (drift < 1e-12).
- Counties with `|p_dom_county| > 5` (8 counties — Columbia, Erie,
  Niagara, Richmond, Rockland, Suffolk, Wayne, Westchester) are
  annotated as **`p_dom_unstable`** because their components offset
  each other near zero net — component multiplier scenarios produce
  outsized swings in those counties and the flag warns downstream
  users.

**Engine extension** in `popfc.models.cohort_component`:

- `project_one_county()` gains three new keyword args:
  `net_mig_components`, `net_mig_dom_multiplier`, `net_mig_int_multiplier`.
- Effective rate (component mode):
  `m_eff = m_dom × dom_mult + m_int × int_mult + delta`.
- **Baseline invariance**: with all multipliers = 1.0 and
  `m_dom + m_int = m_total`, the projection is bit-identical to
  total mode (verified to 1e-9 across all years/sexes/ages).
- The auto-generated `projection_vintage` tag now distinguishes
  `engine_v3_...` (component mode) from `engine_v2_...` (total mode).

**Notebook 07 §7** — new decomposition section: pulls B07001, computes
state-aggregate shape, decomposes statewide, plots f_dom by age band,
plots per-county p_dom distribution (highlighting unstable counties),
plots Washington's m_dom vs m_int by age, and saves
`net_migration_components.parquet` (10,540 rows × 17 cols).

**Notebook 08 §5c** — new component scenarios section runs three
component scenarios alongside the historical-reference framework:
`comp_baseline`, `comp_low_int` (international × 0.5),
`comp_low_dom` (domestic × 0.5). Saves
`county_forecasts_components.parquet`.

**Component scenario impact, Washington 2050**:

| Scenario | 2050 pop | Δ vs comp_baseline |
|---|---|---|
| comp_baseline (= regular baseline) | 47,991 | base |
| comp_low_int | 46,710 | −1,281 |
| comp_low_dom | 50,674 | +2,683 |

Washington's two components are signed-opposite: domestic is net
out (-135/yr), international is net in (+51/yr). Halving
international amplifies the net out-migration → smaller pop.
Halving domestic out-migration → larger pop. The asymmetry
(low_dom Δ > |low_int Δ|) reflects domestic's larger absolute size.

**15 new tests** across `tests/test_migration.py` (B07001 shape
parser, age-band expansion, decomposition cell-sum identity,
opposite-sign components, instability flag, age-tilt zero-factor
matches Tier 1) and `tests/test_cohort_component.py` (baseline
invariance, scenario directionality, delta still applied,
vintage tag distinguishes modes). **182 total tests pass.**

---

## 2026-05-26 — `feat/mortality-usaleep-ratio` (in progress)

Post-review follow-up #2: closes the Batch 7 "queued refinement" by
turning the USALEEP qx-ratio adjustment into the production mortality
schedule for Washington. Other 5 cohort counties continue on NY state
NVSR.

**New code** in `popfc.data.nchs`:

- `usaleep_qx_band_ratio(target, reference)` — per-band qx ratio
  between two USALEEP-aggregate life tables.
- `apply_qx_ratio_to_life_table(nvsr_table, qx_ratios, ...)` —
  rebuild an NVSR-style single-year life table with adjusted qx,
  reconstructed lx/Lx/Tx/ex. Output schema-conforming; vintage gains
  a `_usaleep_adj` suffix.

**Notebook 06 §6c**: builds Washington-adjusted schedule and adds
geoid `36115` rows to both `survival_rates.parquet` and
`life_tables.parquet`.

**Notebook 08**: `survival_geoid="36115" if geoid==WASHINGTON else
"36000"` — Washington uses the adjusted schedule, others use NY
state as before.

**Headline forecast impact** (baseline scenario):

| Year | Pre-adjustment | Post-adjustment | Delta |
|---|---|---|---|
| 2024 | 59,839 | 59,839 | 0 (base year) |
| 2030 | 57,722 | 57,910 | +188 |
| 2040 | 52,979 | 53,361 | +382 |
| 2050 | 47,567 | **47,990** | **+423** |

Right in the +200-500 range predicted in Batch 7. e(0) under the
adjusted schedule is **80.11** vs NVSR NY 2022 baseline **79.53**
(+0.58 years).

**6 new tests** for the qx-ratio helpers (happy path, error paths,
ratio identity, qx clipping at 1.0). 2 existing test assertions
updated to tolerate the new 36115 slices in life_tables.parquet.
**167 total tests pass.**

---

## 2026-05-26 — `feat/data-archival` (merged to main)

Post-review follow-up #1: reproducibility infrastructure. Closes the
loop on a concern surfaced during the V2025 refresh (Census reorganizes
URLs every few years; NYSDOH/IRS data can get withdrawn).

**Code:**

- **`scripts/build_manifest.py`** — generator that walks `data_raw/`,
  computes SHA-256 + size + mtime per file, looks up source URLs in
  the existing `popfc.data.download` registry, and writes
  `data_raw/MANIFEST.toml`. ~120 lines, no external deps beyond what
  the project already has.
- **`data_raw/MANIFEST.toml`** — generated. 102 files indexed,
  ~470 MB total. Committed.
- **Inline-commit of ~10 MB foundational sources**: `data_raw/cdc/`,
  `data_raw/cornell/`, `data_raw/nchs/`, `data_raw/nysdol/`. These
  are the static or near-static reference inputs (CDC Bridged-Race
  discontinued; NCHS NVSR life tables fixed-annual; Cornell PAD
  one-time; NYSDOL Socrata pulls small). Project now reproduces from
  a fresh clone even if all upstream URLs vanish.
- **`.gitignore`** updated to selectively re-include the small subdirs
  + MANIFEST.toml while keeping the heavy ones (acs ~150 MB,
  census ~200 MB, irs ~66 MB, nysdoh ~26 MB) ignored.

**Open follow-ups remaining after this:**

- USALEEP qx-ratio adjustment to NVSR (Batch 7 finding)
- Migration engine extension (Batch 4b — domestic + international as
  separate engine inputs)
- NYSDOH sub-county vital statistics pulls (issue #2)

---

## 2026-05-26 — `feat/mortality-usaleep` (merged to main `a8bdff9`)

Batch 7 of the review (the last in the originally-planned set):
USALEEP-based mortality diagnostic for Washington.

**Code:**

- New `popfc.data.nchs.usaleep_county_life_table()` — aggregates
  tract-level USALEEP life tables into a county-level abridged life
  table. Per band: weighted mean qx and Lx across tracts; lx
  reconstructed from a 100,000 radix; ex re-derived from T(x)/l(x).
  Equal-weight by default; accepts a population-weighted `weights`
  argument when tract pop is available. Caught and documented a
  subtle bug along the way: Lx in USALEEP tract tables is *per-100k
  radix*, so summing across tracts (the naive aggregation) would
  multiply person-years by tract count. The mean is correct.
- Small unrelated cleanup: replaced the IPF divide-by-zero
  `np.where` warning with a clean `np.divide(..., where=)` pattern.

**Empirical finding** (Notebook 06 §6b):

- Washington county-aggregate e(0) (USALEEP 2010-2015): **81.43**
- NY statewide aggregate e(0) (same period, same method): **80.26**
- **+1.17 year Washington mortality advantage**, consistent across all
  age bands

For reference, the forecast's current input (NY NVSR 2022, post-COVID)
has e(0) = 79.53. The pre-COVID USALEEP era looks ~0.7 years better
overall.

**Decision**: keep NY NVSR 2022 as the forecast's default mortality
schedule. Documented reasons:

- Period match (NVSR 2022 → forecast base 2024) is closer than
  USALEEP 2010-2015 → 2024.
- USALEEP is abridged (11 bands); switching the forecast to USALEEP
  would require abridged-to-single-year disaggregation.
- Forecast impact of applying the Washington advantage is modest
  (~+200-500 residents at 2050 against a baseline of 47,567).

**Queued as future refinement**: apply the Washington-vs-NY USALEEP qx
*ratio* as a multiplicative adjustment to NVSR NY 2022 single-year
rates. Captures the Washington advantage while keeping the period
match. The tract aggregator built here is the building block needed.

**Tests:** 6 new for the aggregator. **161 total pass.**

This concludes the originally-planned review batch list (Batches
1-7). Open follow-ups noted across the changelog:
- `feat/data-archival` — manifest + small files inline (deferred from
  the V2025 refresh)
- `feat/migration-decomposition-engine` (Batch 4b) — extend the
  engine to project domestic + international separately
- USALEEP qx-ratio adjustment to NVSR (this batch)
- NYSDOH sub-county vital statistics pulls (issue #2)

---

## 2026-05-26 — `feat/town-forecast-v2` (merged to main `51e3465`)

Batch 6: better Washington town forecasts. Two methodology upgrades
targeting the most-flagged weakness from earlier batches — small-area
ACS sampling noise compounding into runaway per-town projections.

**Code:**

- **`popfc.models.hamilton_perry.cohort_change_ratios_multi_vintage()`**
  — new helper that reads `town_agesex_history` (built in Batch 5)
  and averages CCRs across every available 5-year-midpoint vintage
  pair. For NY MCDs this yields ~10 pairs per (geoid, sex, age_band)
  cell. Per-pair CCRs are clipped to `(0.85, 1.20)` before averaging
  so no single noisy year-pair can dominate.
- **`popfc.constrain.ipf` — new module** with `apply_ipf_constraint()`.
  Single-pass column-only constraint when row targets are omitted
  (equivalent to per-column raking); biproportional iterative fitting
  when both marginals are specified. Replaces pro-rata as the town
  forecast's default constraint.

**Notebook 09:**

- §2 now computes both v1 (single-vintage) and v2 (multi-vintage)
  CCRs side by side.
- §3 projects all 17 towns under both CCR methods.
- §4 applies IPF (v2 production) using the county-forecast 5-yr-band
  pyramid as the column marginal. Verified: IPF identity holds
  exactly (cross-town sums match the county pyramid to float
  precision at every (sex, age_band) cell).
- §4b new: direct v1-vs-v2 side-by-side comparison per town with
  back-to-back bar chart.

**Headline corrections (baseline scenario, 2022 → 2047):**

| Town | v1 (pro-rata) | v2 (IPF + multi-vintage) |
|---|---|---|
| Hampton | +188% (noise artifact) | **−9.4%** |
| Whitehall | small decline | **+35.4%** (real grower revealed) |
| Greenwich | +29% | −32.3% (v1 growth was partly noise) |
| Cambridge | +20% | −30.0% (same) |
| Dresden | sharp decline | −50.1% |

The county total is unchanged — IPF constrains the cross-town sum to
the same county forecast that v1 was constrained to. The
redistribution across towns is what improved.

**Tests:** 8 new (4 multi-vintage CCR, 4 IPF). **155 total pass.**

**Methodology.md** gains a "Town forecast v2 — multi-vintage CCRs +
IPF (current default)" section in §Methods documenting both
improvements and the v1 weaknesses they address.

---

## 2026-05-26 — `feat/town-historicals` (merged to main `6f61aff`)

Batch 5 of the review: statewide NY town historical data + a
rural-growth descriptive notebook.

**Data assembled (idempotent, built by Notebook 11 §0):**

- **`data_interim/town_agesex_history.parquet`** — every NY MCD's
  age × sex pyramid across 15 ACS 5-year vintages (2009-2024 except
  2020). 1,024 MCDs × 15 vintages × 2 sexes × 18 5-yr age bands ≈
  552k rows. Built by pulling B01001 statewide at every available
  vintage and aggregating via the existing Hamilton-Perry
  age-band helper.
- **`data_interim/town_total_pop_history.parquet`** — annual MCD
  totals from PEP `sub-est2025` (2020-2025) plus 5-year-midpoint
  totals from the ACS frame above (~2007 to ~2022). Multi-source
  long-format.

**New API pulls:** added 13 ACS B01001 vintages (statewide NY MCDs)
to the cache. Vintage 2020 is intentionally absent — Census did not
release ACS 5-yr 2016-2020 due to COVID survey disruption.

**Operational fix:** `CENSUS_API_KEY` was being set per-session via
`export`. Moved the export to `~/.profile` (instead of `~/.bashrc`,
because Ubuntu's stock `~/.bashrc` has the "if not interactive,
return" guard at the top, so the export there would never run in
non-interactive shells). Login shells now pick up the key
unconditionally.

**Notebook 11 — `notebooks/11_rural_town_analysis.ipynb`**
(descriptive, not in the forecast DAG):

§1-2: Per-MCD population change first-vs-latest ACS observation. 377
rural NY MCDs (pop ≤ 2,000 at latest obs); 140 grew, 224 shrank, 13
~flat. Hampton (Washington Co) shows up as a real grower (+67%
2009→2024), which explains its outlier appearance in the Notebook 09
town forecast (where Hamilton-Perry on small populations amplified
the historical growth into the +188% forecast).

§3: Component decomposition via **age-aware proportional allocation**
(per user feedback that births should be allocated by share of women
of childbearing age, not total pop):

| Component | Allocator |
|---|---|
| Births | Town's share of county women aged 15-49 |
| Deaths | Town's share of county pop aged 65+ |
| Domestic / international migration | Town's share of total population |

Verified that per-county allocated sums exactly match published
county components. Documented as a first-pass approximation in
methodology.md.

§4: Counterfactual lens — if each top-grower's recent net migration
rate were sustained another decade, the implied 2035 population.
Pure arithmetic; not a forecast.

§5: Pattern summary. Most rural NY MCDs lose population; the few
growers tend to have **domestic migration as the dominant
component**. Consistent with the Batch 3 historical-reference
scenario framework — meaning real rural growth has occurred and is
reflected in the engine's "best window" scenarios.

**147 tests pass.** No new tests added in this batch — the new code
is all notebook-level + idempotent build helpers; the building blocks
(ACS loader, age-band aggregator, components data) all have existing
test coverage.

---

## 2026-05-26 — `feat/migration-decomposition` (merged to main `4faf665`)

Batch 4 of the review: migration depth. Surfacing the
domestic-vs-international split + IRS gross flow detail in the
historical analysis. The original Batch 4 scope also included
extending the engine to project domestic and international
separately, but that work has been re-scoped to a follow-up batch
(see "deferred" below).

**What landed:**

- **`popfc.data.irs.load_irs_county_migration`** — new loader for
  IRS SOI county migration data (the gross in/out flows from tax-
  return address changes). Schema documented in
  `src/popfc/data/irs.py`; handles all summary-row sentinels
  (96/97/98 = totals; 57-59 = aggregate buckets; non-migrant rows
  detected by partner_geoid == anchor_geoid).
- **Two new DownloadSpecs** for the 2022-2023 vintage:
  `countyinflow2223.csv` and `countyoutflow2223.csv`. Filename pattern
  is parameterized so back-vintages (e.g., 2021-22, 2020-21) can be
  added by registering with a different `vintage_tag`.
- **Discovery / correction**: the pre-existing `data_raw/irs/*.csv`
  files (filenames like `22incyallagi.csv`) turned out to be
  county-level INCOME tax statistics (returns, AGI, wages by income
  bracket), NOT migration data. Decoded "in" as "income" rather than
  "inflow". The actual migration files are now in the same directory
  under `countyinflow<YYZZ>.csv` / `countyoutflow<YYZZ>.csv`.
- **Notebook 02 §4b** — Historical migration decomposition for all
  six cohort counties. Annual bars of `domestic_mig` +
  `international_mig` + net per county, plus the IRS 2022-2023 gross
  flow lookup. Surfaces patterns like Washington's post-COVID
  international uptick (+15/yr → +175/yr) and the cross-source
  net-domestic agreement.
- **`docs/methodology.md`** — new "Migration decomposition — domestic
  vs international, what we can see" section. Documents what each
  source publishes, the age × sex coverage gap (PEP and IRS county
  don't carry age), and the data limitations that constrain a clean
  engine extension.

**Deferred to a follow-up `feat/migration-decomposition-engine` batch:**

The original Batch 4 plan included extending `project_one_county()`
with separate `net_mig_domestic` and `net_mig_international` rate
vectors so scenarios could vary the two components independently
("what if domestic recovers but international stays elevated?").
After exploring the data more closely:

- ACS B07001 gives county-level age bands for INFLOWS only (lived-1-
  year-ago breakdown by age × component-of-origin) — useful for the
  inflow age shape but doesn't directly source outflow profiles.
- County-level IRS has no age detail (only state-level files do).
- Estimating per-component age × sex profiles requires a compromise
  on outflows (symmetric-to-inflow assumption, or state-level IRS
  by-age data) and a small design conversation.

This is meaningful work (~1-2 days) that should get its own branch +
explicit design choice on the outflow assumption. The methodology
section now documents what the extension would do and what
constraints it would face.

---

## 2026-05-26 — `feat/scenarios-historical` (merged to main `84da257`)

Batch 3 of the review: replace multiplicative migration scenarios with
a historical-reference framework grounded in each county's own
observed experience.

The old design applied scalar multipliers (`net_mig_multiplier`) to
per-cohort migration rates. That works poorly when rates are signed
(e.g., Washington has positive net in-migration of kids aged 0-4 and
negative net out-migration at working ages — multiplying by 1.30
amplifies *both*, which is rarely the intended scenario). It also
produced uninterpretable scenario bands: the multiplier ±30% on small
net numbers gave very narrow ranges (~1,700 person spread at 2050 for
Washington).

The new design:

- **`popfc.models.migration.historical_reference_periods()`** — per
  county, find best/worst/current rolling 5-year windows of net
  migration (PEP `net_mig` / mid-year pop). Returns rate + year-range
  per window.
- **`popfc.models.cohort_component.project_one_county()`** gains a new
  `net_mig_delta` argument: an additive shift to per-(age, sex)
  migration rates. Effective rate is `m × multiplier + delta`. The
  multiplier is kept for back-compat; new code uses `delta`.
- **Notebook 08** computes per-county scenarios from
  `historical_reference_periods()`:
  - baseline = current rate (delta = 0)
  - low = if migration matched the *worst* observed 5-year window
    (delta = worst_rate − current_rate)
  - high = if migration matched the *best* observed window
- **New methodology section** (`docs/methodology.md`) explains the
  framework and reports the Washington reference periods.
- **5 new tests** for `historical_reference_periods` covering schema,
  three-windows-per-county, ordering invariants, sparse-data handling,
  and arithmetic correctness. 135 tests pass.

**Washington 2050 (baseline) didn't change** — that's by construction,
since baseline uses the same per-cohort rates as before. The
**range widens dramatically** because low/high now reflect real
extremes:

- Old (multiplier): low 46,642 / baseline 47,567 / high 48,366 — spread 1,724.
- New (historical): low 43,203 / baseline 47,567 / high 51,469 — spread 8,266.

Concretely, Washington's "worst observed 5-year migration window"
(2013-2017) was -0.41%/yr; if migration matched that going forward,
the county lands at ~43,200 by 2050 (-28%). "Best observed"
(2018-2022, brief near-balanced period) was -0.05%/yr; matching that
yields ~51,500 (-14%).

Status: in progress on the branch.

---

## 2026-05-25 — `feat/outlier-audit` (merged to main `5ca03e6`)

Batch 2 of the post-V2025-refresh review: explicit outlier-detection
sections in every notebook that produces forecast inputs, plus a
cohort-level data-quality summary in Notebook 10.

- **Notebook 01 §4b** — statewide source-disagreement audit. Flags
  county-years where `(max - min) / max > 0.5%` across available
  sources. Top offender: Hamilton County (7-15% spread across multiple
  years). Cohort: Washington is the cleanest (17% of years flagged);
  Saratoga and Warren show ~38% (decennial-seam intercensal vs
  postcensal drift, which the reconciliation rule already handles).
- **Notebook 02 §2.6** — explicit identity-check thresholds:
  `|residual|/pop > 5‰`, plus births/deaths YoY changes > 20%.
  Surfaces the known PEP decennial-seam artifact (partial-year
  births at 2010/2020 → 4× "jump" at 2011/2021). Notebook 05 already
  works around this by using rate-based annualization.
- **Notebook 03 §2b** — across all 62 NY counties, gap between the
  4/1/2020 census enumeration and 7/1/2020 estimate. Cohort all
  within ±0.5%; small counties (Hamilton) and NYC boroughs are the
  outliers.
- **Notebook 05 §6b** — extreme ASFR scaling factor `k` and implied
  TFR. Real outliers surfaced: Tompkins County (Cornell U) at
  TFR ~0.75; Rockland County (Orthodox communities) at TFR ~3.3.
- **Notebook 07 §4b** — implausible per-cohort migration rates
  `|m_rate| > 20%/yr`. 1.3% of cells flagged; concentrated in small
  rural counties and college towns. Cohort counties: 0-2 flagged
  cells each (Washington 1).
- **Notebook 10 §5b** — cross-notebook outlier summary. Per-cohort-
  county table consolidating flag counts from all five audits, plus
  reading guide. Conclusion: cohort-county forecast inputs are clean;
  the constraining limitations are *methodological* (single net
  migration rate, scenario knobs, national ASFR pattern) rather
  than data-quality.

Status: in progress on the branch. Pushed once complete.

---

## 2026-05-25 — `feat/quickfixes-batch1` (merged to main `b384ab1`)

Batch 1 of the post-V2025-refresh review: quick wins, plus the
methodology book as the centerpiece.

- **`docs/methodology.md`** — new comprehensive reference: acronyms
  (ACS, ASFR, CCM, CCR, CWR, MCD, NCHS, NVSR, NYSDOH, NYSDOL, PEP, SYA,
  USALEEP, plus more); demographic notation (l(x), L(x), q(x), S(x),
  ω, P(x,t), CCR); plain-language method explanations (cohort-component
  projection, survival from life tables, Preston open-band formula,
  scaled fertility, residual migration, Hamilton-Perry, pro-rata
  constraint); data-source quick reference; methods-we-use vs
  methods-we-don't table.
- **NYSDOL vintage now reflects data publication, not retrieval.**
  Filenames carry both: `..._d20260401_r20260525.csv` = data
  published 2026-04-01, retrieved 2026-05-25. Parquet `vintage` column
  reads `nysdol_2026-04-01`. Loader's `_derive_vintage` parses the
  publication date; legacy single-date filenames fall back to
  `nysdol_retrieved_<date>`.
- **Forecast plots gain history + speculation emphasis.** Notebooks 08
  and 10: all forecast time-series plots now show reconciled history
  back to 2015 (~10 years of context). Years beyond 2035 are visually
  deemphasized via a faint grey band + "more speculative beyond 2035"
  annotation. Parquet retains full 2024-2050 horizon; only display
  changes.
- **"Headline" jargon removed** from plot titles and section headers
  ("Headline — Washington" → "Main projected trajectory — Washington").
- **ASFR documentation clarified** in notebook 05: explicit
  "national pattern, local level" walk-through with the small-N
  rationale (Washington has ~545 births / 30 reproductive ages = 18
  per age, too noisy to fit locally).
- **`Makefile`** — convenience targets: `make help | refresh-data |
  build-nb | run-all | test | export-final | all`. Uses
  `.venv/bin/python` directly.
- **`docs/workflow.md`** — clarified the decennial-year rule (every
  retained value is July-1; April-1 census enumerations stay in
  `population_all_sources` for QA only). Documented the ACS pull
  mechanism (hand-rolled wrapper, no third-party package, JSON cache
  layout). Documented the NYSDOL filename convention.
- **`docs/changelog.md`** — this file. New convention for "what we did
  recently"; `docs/planning.md` retains the historical phase narrative.

Status: in progress on the branch. Pushed once complete.

---

## 2026-05-24 — `feat/data-refresh-v2025` (merged to main `3111c0f`)

End-to-end pipeline refresh on the latest available upstream data.

- **Census PEP V2025** (`co-est2025-alldata.csv`, released 2026-03-26)
  replaces V2024 — extends totals + components of change through 2025.
- **Census SYA V2024** (`cc-est2024-syasex-36.csv`, released
  2025-06-26) replaces V2023 — extends age × sex through 2024.
  YEAR-code 6 added to the SYA loader (`_SYA_YEAR_MAP_V2024`).
- **Census V2025 subcounty** (`sub-est2025.csv`) dropped into
  `data_raw/` but unused by the pipeline currently (kept as a future
  hook for town-base anchoring).
- **NYSDOL** refreshed from data.ny.gov (now through 2025). Loader
  gains space-to-underscore column normalization for the direct-download
  header style.
- **`data_interim/county_agesex_1990_2023.parquet`** →
  **`county_agesex_1990_2024.parquet`** (one more year).
- **Forecast base year**: 2023 → 2024. Cohort-component run now
  2024-2050 (was 2023-2050).
- **Migration averaged over 4 year-pairs** (2020-21..2023-24) instead
  of 3.
- **Washington baseline 2050: 47,567** (was 45,342 from the 2023
  base) — less pessimistic, mostly because the 2023-24 year softened
  the residual-method migration average and partly because the base
  year shifted one year forward.
- **`download.py`** extended with `DownloadSpec`s for Census PEP +
  SYA + sub-est + NYSDOL so refreshes are one command.
- **130 tests passing** after refresh. SYA test fixtures updated to
  V2024 expectations.

Open follow-up (deferred to a separate branch): `feat/data-archival`
will add `data_raw/MANIFEST.toml` with SHA-256 hashes + URLs and
commit small foundational raw files inline for long-term
reproducibility against URL rot.

---

## Earlier work

For the original Phase 1-5 build (data reconciliation → external data
loaders → cohort-component engine → town forecasts → reporting),
see `docs/planning.md` (sections "Phase 1" through "Phase 5"). Those
sections document the original development; the changes since merge
to main are tracked in this file.
