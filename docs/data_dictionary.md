# Data dictionary

Schemas and column descriptions for every artifact in `data_interim/`
(intermediate pipeline outputs) and `data_final/` (cleaned exports for
downstream use). Schemas are also defined as Python constants in
`src/popfc/data/_common.py` and `src/popfc/models/*.py`; this file is
the human-readable mirror.

Conventions:

- **FIPS** are zero-padded strings (`"36"`, `"115"`, `"36115"`). Never
  integers — leading zeros matter for parsing.
- **`geoid`** is the full identifier: 5 chars for a county
  (`"36115"`), 10 for an MCD (`"3611530037"`), 11 for a tract
  (`"36115080100"`), or `"US"` for national-level rows.
- **`population`** is nullable `Int64` for counts, `Float64` for rates
  or projection outputs (we keep fractional projection values; round
  for display only).
- Provenance columns (`source`, `vintage`, `notes`) travel with every
  row so any value can be traced back to its upstream file.

------------------------------------------------------------------------

## `data_interim/` — pipeline outputs

These files are produced by Notebooks 01–09. They carry full schema
detail and intermediate steps useful for debugging or extending the
pipeline. Always regenerable from `data_raw/` by re-running the
notebooks.

### `population_all_sources.parquet` (Notebook 01) — POP_LONG_COLUMNS

Stacked raw population series from all upstream sources, with vintage
overlap preserved. Used for the reconciliation diagnostics, not
consumed by downstream code directly.

| Column        | Type            | Description |
|---------------|-----------------|-------------|
| `state_fips`  | string (2 chars) | "36" for NY |
| `county_fips` | string (3 chars) | "115" for Washington; "000" for state-level rows |
| `geoid`       | string (5 chars) | `state_fips + county_fips` |
| `geography`   | string           | Human-readable name (e.g., "Washington County") |
| `year`        | Int64            | Calendar year |
| `kind`        | string           | `estimate` / `estimates_base` / `census` / `projection` / `intercensal` |
| `population`  | nullable Int64   | Population count |
| `source`      | string           | `census_pep` / `nysdol` / `cdc_bridged` / `nysdoh` / `cornell_pad` |
| `vintage`     | string           | Source-specific vintage tag (e.g., `v2025`, `nysdol_2026-05-24`) |
| `notes`       | string           | Free-form notes |

### `population_reconciled.parquet` (Notebook 01) — POP_LONG_COLUMNS + `rule`

The single authoritative population per (geoid, year). Same schema as
`population_all_sources.parquet` plus one extra column:

| Column | Type | Description |
|--------|------|-------------|
| `rule` | string | Why this row was chosen: `july1_nysdol_intercensal` (2000-2019) or `july1_census_pep` (2020+) |

Coverage: 63 entities (62 NY counties + state total) × 26 years
(2000-2025). 1,638 rows.

### `county_components.parquet` (Notebook 02) — COMPONENTS_LONG_COLUMNS

Census PEP components of change in long form.

| Column        | Type            | Description |
|---------------|-----------------|-------------|
| `state_fips`  | string           | "36" |
| `county_fips` | string           | 3-char FIPS |
| `geoid`       | string           | 5-char FIPS |
| `geography`   | string           | Human-readable name |
| `year`        | Int64            | Calendar year |
| `measure`     | string           | `births` / `deaths` / `natural_change` / `international_mig` / `domestic_mig` / `net_mig` / `residual` / `gq_estimate` / `pop_change` / `rate_births` / `rate_deaths` / etc. |
| `value`       | nullable Float64 | Count (Int-like) or rate (per 1,000) depending on measure |
| `source`      | string           | `census_pep` |
| `vintage`     | string           | `v2020` or `v2025` (whichever vintage is latest for that year) |
| `notes`       | string           |             |

Coverage: 14,742 rows (2010-2025).

### `county_agesex.parquet` (Notebook 03) — AGESEX_LONG_COLUMNS

Single-year-of-age × sex × year population, stitched across CDC
Bridged-Race (Washington 1990-2020) and Census SYA (all NY counties,
2020 through the latest vintage year — 2025 under Vintage 2025). Named
`county_agesex_1990_2024.parquet` before 2026-11-30.

| Column           | Type           | Description |
|------------------|----------------|-------------|
| `state_fips`     | string         | "36" |
| `county_fips`    | string         | 3-char FIPS |
| `geoid`          | string         | 5-char FIPS |
| `geography`      | string         | Human-readable name |
| `year`           | Int64          | Calendar year |
| `kind`           | string         | `estimate` / `census` / `estimates_base` / `projection` |
| `sex`            | string         | `M` / `F` |
| `age`            | Int64          | 0-85 (top-coded at 85) |
| `age_top_coded`  | bool           | True only for the 85+ row |
| `population`     | nullable Int64 | Count |
| `source`         | string         | `cdc_bridged` / `census_sya` |
| `vintage`        | string         | Source-specific tag |
| `notes`          | string         |             |

Coverage: 79,980 rows under Vintage 2025.

### `life_tables.parquet` (Notebook 04) — LIFE_TABLE_COLUMNS

NCHS period life tables (US national + NY state) and USALEEP tract-
level small-area tables.

| Column        | Type           | Description |
|---------------|----------------|-------------|
| `geoid`       | string         | `"US"` / `"36000"` (NY state) / 11-char tract ID |
| `geography`   | string         | Name |
| `year_start`  | Int64          | First year of the period table |
| `year_end`    | Int64          | Last year of the period (same as start for single-year tables) |
| `sex`         | string         | `All` / `M` / `F` |
| `age`         | Int64          | Start age of the band (0, 1, 5, …) |
| `age_band`    | string         | `"0-1"`, `"1-5"`, `"85+"`, `"100+"`, `"Under 1"` |
| `qx`          | nullable Float64 | Probability of dying between x and x+n |
| `lx`          | nullable Float64 | Number surviving to exact age x (radix 100,000) |
| `Lx`          | nullable Float64 | Person-years lived between x and x+n |
| `ex`          | nullable Float64 | Expectation of life at age x (years) |
| `source`      | string         | `nchs_nvsr` / `nchs_usaleep` |
| `vintage`     | string         | `nvsr74-06` (US 2023), `nvsr74-12` (NY 2022), `usaleep_2010_2015` |
| `notes`       | string         |             |

Coverage: 793 rows (303 US + 303 NY + 187 Washington USALEEP tracts).

### `asfr.parquet` (Notebook 05) — ASFR_LONG_COLUMNS

County-year age-specific fertility rates, scaled from the NCHS 2023
national reference schedule.

| Column              | Type            | Description |
|---------------------|-----------------|-------------|
| `geoid`             | string          | 5-char FIPS |
| `geography`         | string          | Name |
| `year`              | Int64           | Calendar year |
| `sex`               | string          | Always `F` (ASFR defined for women) |
| `age`               | Int64           | Mother's age (10-49) |
| `asfr_per_1000`     | nullable Float64 | Births per 1,000 women per year |
| `ref_source`        | string          | Origin of the reference schedule (`nchs_nvsr`) |
| `ref_vintage`       | string          | Reference vintage tag |
| `scaling_factor`    | Float64         | Multiplicative `k` applied to the national schedule |
| `implied_tfr`       | Float64         | `sum(asfr_per_1000)/1000` |
| `observed_births`   | nullable Float64 | Total births used in the scaling |
| `notes`             | string          |             |

Coverage: 12,760 rows (62 counties × 5 years 2020-2024 + Washington
× 9 historical years 2011-2019).

### `survival_rates.parquet` (Notebook 06) — SURVIVAL_RATES_COLUMNS

Single-year survival rates derived from period life tables.

| Column         | Type            | Description |
|----------------|-----------------|-------------|
| `geoid`        | string          | `"US"` or `"36000"` (NY state) |
| `geography`    | string          | Name |
| `year_start`   | Int64           | Source life-table year |
| `year_end`     | Int64           | Same as `year_start` for single-year tables |
| `sex`          | string          | `All` / `M` / `F` |
| `band_type`    | string          | `birth` / `closed` / `boundary` |
| `age`          | Int64           | `-1` for birth rows; `x` (source age) for closed bands; `ω` for the boundary |
| `Sx`           | nullable Float64 | Survival probability in (0, 1] |
| `source`       | string          | `nchs_nvsr` |
| `vintage`      | string          |             |
| `notes`        | string          | For birth/boundary rows includes the L values |

Coverage: 606 rows (6 slices × 101 rates per slice).

### `county_agesex_history.parquet` (Notebook 14) — HISTORY_COLUMNS

County population by sex and single year of age (top code 85), July 1,
1990 to the launch year, all 62 NY counties. One series built for the
back-test from three sources.

| Column | Description |
|--------|-------------|
| `state_fips`, `county_fips`, `geoid`, `geography` | County |
| `year`, `sex`, `age` | July 1 year; `M` / `F`; single year of age |
| `population` | People |
| `value_status` | `observed` (as published) or `controlled` (2010-2019: fitted to intercensal age groups) |
| `method` | How the value was made |
| `raw_population` | The published single-year value before fitting |
| `source`, `vintage`, `notes` | `nchs_bridged` (1990-2009), `nchs_bridged+census_pep` (2010-2019), `census_sya` (2020 on) |

Raw files: `data_raw/cdc/bridged_race/*.zip` (NCHS; not in git) and
`data_raw/census/2010-2020/intercensal/cc-est2020int-agesex-36.csv`.

### `county_backtest_totals.parquet` (Notebook 14) — BACKTEST_TOTAL_COLUMNS + errors

One row per county × method × launch year × forecast year.

| Column | Description |
|--------|-------------|
| `geoid`, `geography` | County |
| `method`, `window` | Method label; migration window in years (0 for "no change") |
| `launch_year`, `year`, `horizon` | Launch year, forecast year, years between |
| `forecast`, `actual` | Forecast and published total population |
| `forecast_residents`, `actual_residents` | The same without state prisoners (missing for methods that do not set them aside) |
| `special_at_launch`, `special_actual` | State prisoners held in the forecast; state prisoners counted that year |
| `pct_error`, `abs_pct_error`, `pct_error_residents` | Forecast over published, percent; positive = too high |
| `launch_population` | Published total in the launch year |

### `county_backtest_age_error.parquet` (Notebook 14)

One row per county × method × launch year × horizon (5, 10, 15, 20,
25): `misallocated_pct`, the percent of people in the wrong sex ×
5-year age group.

### `special_population.parquet` (Notebook 04) — UNDER_CUSTODY_COLUMNS

State prison population: people under custody on March 31 of each
year, 2008 on, for every NYS DOCCS facility. The forecast sets this
population aside (methodology, "Special populations").

| Column | Description |
|--------|-------------|
| `state_fips`, `county_fips`, `geoid`, `geography` | County the facility stands in |
| `mcd_geoid` | Town the facility stands in, where verified (Washington County only); otherwise null |
| `year` | Snapshot year (count is for March 31) |
| `facility` | Facility name, housing units rolled up |
| `housing_unit` | The source's own housing facility name |
| `sex`, `age` | `M` / `F`; single year of age |
| `population` | People |
| `source`, `vintage`, `notes` | `nysdoccs`, `doccs_under_custody` |

Raw file: `data_raw/nysdoccs/under_custody_by_facility_sex_age.csv`
(counts by snapshot year × housing facility × gender × age, from
data.ny.gov `55zc-sp6m`).

### `net_migration_rates.parquet` (Notebook 07) — NET_MIGRATION_RATES_COLUMNS

**Domestic** migration rates by the residual method, pooled over the 20
year-pairs before the launch year, measured on the population without
state prisoners and after taking international migrants out. `notes`
says so on every row. Survival in the residual is the county schedule
scaled to the window's published deaths (`mortality_calibration.parquet`,
use `measuring migration`).

| Column          | Type            | Description |
|-----------------|-----------------|-------------|
| `geoid`         | string          | 5-char FIPS |
| `geography`     | string          | Name |
| `year_basis`    | string          | The year-pairs pooled (e.g., `"pooled over 20 pairs, 2005-2006 through 2024-2025"`) |
| `sex`           | string          | `M` / `F` |
| `band_type`     | string          | `closed` / `boundary` |
| `age`           | Int64           | Destination age (x+1 for closed, ω for boundary) |
| `source_age`    | Int64           | Source age (x for closed; ω-1 for boundary) |
| `m_rate`        | nullable Float64 | Net domestic migrants per person of the source age, per year (can be ±) |
| `n_year_pairs`  | Int64           | Number of year-pairs pooled |
| `notes`         | string          | What was removed before measuring |

Coverage: 10,540 rows (62 counties × 2 sexes × 85 ages).

### `net_migration_rates_alternatives.parquet` (Notebook 07)

Same columns plus `variant`, for comparison only (10,540 rows each):

| `variant` | What it is |
|---|---|
| `previous_window_total` | Five-year average rates, international left in, state survival schedule (the method until 2026-12-02) |
| `window_total` | 20-year pooled rates, international left in, county schedule |
| `domestic_state_schedule` | 20-year domestic rates measured against the unscaled state schedule (the method before the deaths calibration) |
| `domestic_forecast_schedule` | 20-year domestic rates measured against the forecast schedule (one schedule for both uses) |

### `survival_rates_county.parquet` (Notebook 07) — SURVIVAL_RATES_COLUMNS

One survival schedule per NY county, top code 85: the NY State 2022
schedule raised to the county's forecast scale `k` (deaths of the last
three years). The forecast uses it. `vintage` ends in
`_deaths_2023-2025`; `notes` states the scale. 10,664 rows (62 counties
× 2 sexes × 86 rows: births, ages 0-83, and the 85+ boundary).

### `mortality_calibration.parquet` (Notebook 07) — MORTALITY_CALIBRATION_COLUMNS + `use`

Two rows per county.

| Column | Type | Description |
|---|---|---|
| `geoid`, `geography` | string | County |
| `use` | string | `measuring migration` (deaths over the window) or `forecast` (deaths of the last three years) |
| `calibration_years` | string | First and last year, e.g. `2023-2025`; years end July 1 |
| `n_years` | int | Years of deaths used |
| `published_deaths` | float | Census Bureau deaths summed over those years |
| `reference_deaths` | float | Deaths the unscaled state schedule implies for the same years |
| `mortality_scale` | float | `k`: county survival = state survival ** k; death rates about k times the state's |
| `reference_geoid` | string | The schedule scaled (`36000`) |
| `source`, `vintage`, `notes` | string | Deaths source and vintages; `notes` lists the years when one is skipped (2010) |

### `international_migration_history.parquet` (Notebook 07) — INTERNATIONAL_HISTORY_COLUMNS

Net international migration per year ending July 1, 2001 through the
launch year, for every NY county, every state, and the US (`geoid`
`US`, the sum of the state rows).

| Column | Type | Description |
|---|---|---|
| `geoid`, `geography` | string | County or state FIPS and name; `US` for the national total |
| `year` | int | Year ending July 1 |
| `international_mig` | float | Net international migrants |
| `value_status` | string | `observed` (published) or `estimated` (2010: April-June value plus 0.75 of the 2009 value) |
| `method` | string | How the value was obtained |
| `source`, `vintage`, `notes` | string | `census_pep`; `v2009`, `v2020`, or `v2025`; the arithmetic for estimated rows |

### `international_age_pattern.parquet` (Notebook 07) — AGE_PATTERN_COLUMNS

Share of net international migrants in each sex and single year of age
(0 to 85+), national, from the Census Bureau's 2023 National Population
Projections, projection years 2026-2035. Columns: `sex`, `age`, `share`
(sums to 1; negative at some older ages), `source`, `vintage`, `notes`.
172 rows.

### `migration_by_year.parquet` (Notebook 07) — RESIDUAL_BY_YEAR_COLUMNS

Implied migrants per county and year over the 20-year window.

| Column | Type | Description |
|---|---|---|
| `geoid`, `geography` | string | County |
| `year` | int | End year of the year-pair |
| `start_population` | float | Household population at the start of the pair |
| `net_migrants` | float | Residual: end population minus survivors, ages 1 and over |
| `international_migrants` | float | Published county total spread by the national age pattern, ages 1 and over |
| `domestic_migrants` | float | `net_migrants` minus `international_migrants` |

### `international_migration_assumptions.parquet` (Notebook 08)

Net international migration the forecast assumes, per cohort county,
forecast year, and scenario. Columns: `geoid`, `geography`, `year`,
`scenario`, `international_mig` (people), `national_nim` (the US level
assumed), `share` (the county's share of the US total), `share_years`,
`source`, `vintage`, `notes` (the national path in words). 450 rows.

### `county_forecasts_sensitivity.parquet` (Notebook 08)

Total population per cohort county and year with one assumption changed
from the baseline. Columns: `geoid`, `geography`, `year`, `variant`,
`population`. Variants: `baseline`; two earlier methods; one survival
schedule for both migration and forecast; international left in the
rates; three international paths; domestic worst and best five years;
fertility 15% lower and higher. Replaces
`county_forecasts_components.parquet`, which the pipeline no longer
writes.

### `county_forecasts.parquet` (Notebook 08) — PROJECTION_COLUMNS

Single-year-of-age cohort-component projections for cohort counties.

| Column                | Type            | Description |
|-----------------------|-----------------|-------------|
| `geoid`               | string          | 5-char FIPS |
| `geography`           | string          | Name |
| `year`                | Int64           | Calendar year (launch year-2050; launch year is 2025 under Vintage 2025) |
| `sex`                 | string          | `M` / `F` |
| `age`                 | Int64           | 0-85 (top-coded at 85) |
| `population`          | nullable Float64 | Projected pop |
| `scenario`            | string          | `baseline` / `low` / `high` |
| `projection_vintage`  | string          | Tag identifying the engine run (e.g., `engine_v1_asfr_x1.0_netmig_x1.0`) |

Coverage: 80,496 rows (6 counties × 3 scenarios × 26 years × 2 sexes × 86 ages).
The launch-year rows equal `launch_population.parquet` for the same counties.

### `launch_population.parquet` (Notebook 08) — LAUNCH_POPULATION_COLUMNS

Launch-year age × sex population for all 62 NY counties, built by
`popfc.launch.build_launch_population`. The launch year is the latest
year with a published county total; each county sums to that total.

| Column            | Type             | Description |
|-------------------|------------------|-------------|
| `state_fips`, `county_fips`, `geoid`, `geography` | string | Standard identifiers |
| `year`            | Int64            | Launch year (July 1) |
| `sex`             | string           | `M` / `F` |
| `age`             | Int64            | 0-85 (top-coded at 85) |
| `age_top_coded`   | bool             | True only for the 85+ row |
| `population`      | nullable Float64 | The value the forecast launches from |
| `value_status`    | string           | `observed` (published detail, unchanged) / `controlled` (published detail scaled to a newer published total) / `estimated` (older detail aged forward by the engine, then scaled) |
| `method`          | string           | `published_detail` / `published_detail_scaled_to_total` / `aged_forward_<n>yr_scaled_to_total` |
| `raw_population`  | nullable Float64 | Value before scaling to the control total |
| `control_factor`  | float            | `control_total / sum(raw_population)` for the county; exactly 1.0 when observed |
| `control_total`   | float            | Published county total the detail sums to |
| `control_source`, `control_vintage` | string | Where the total came from (e.g., `census_pep`, `v2025`) |
| `detail_year`     | Int64            | Year of the published detail we started from |
| `detail_source`, `detail_vintage` | string | Where the detail came from (e.g., `census_sya`, `sya_v2025`) |
| `source`, `vintage` | string         | The detail's source/vintage when observed; `popfc_launch` and `<detail vintage>+<control vintage>` otherwise |
| `notes`           | string           | Plain-language account of how we built the row, including the rates used for any ageing step |

Coverage: 10,664 rows (62 counties × 2 sexes × 86 ages). Under Vintage
2025 every county is `observed`.

### `launch_summary.parquet` (Notebook 08) — LAUNCH_SUMMARY_COLUMNS

One row per county: `geoid`, `geography`, `year`, `population` (launch
total), `value_status`, `method`, `raw_total` (sum before scaling),
`control_total`, `control_factor`, `control_source`, `control_vintage`,
`detail_year`, `detail_source`, `detail_vintage`, `notes`. 62 rows.

### `launch_components.parquet` (Notebook 08) — LAUNCH_COMPONENT_COLUMNS

Components of change for every NY county (plus the state row `36000`)
and year, 2010 through the launch year. One row per (county, year,
measure). Built by `popfc.launch.build_component_history`.

| Column               | Description |
|----------------------|-------------|
| `state_fips`, `county_fips`, `geoid`, `geography` | County identifiers and name |
| `year`               | Year ending July 1 (2020 covers April-June only) |
| `measure`            | `births` / `deaths` / `natural_change` / `domestic_mig` / `international_mig` / `net_mig` / `residual` / `pop_change` |
| `value`              | Persons (fractional if estimated) |
| `value_status`       | `observed` (published, unchanged) / `controlled` (from published totals) / `estimated` (filled by us) |
| `method`             | `published`, `difference_of_published_totals`, `last_value_carried_forward`, `births_minus_deaths`, `population_change_minus_natural_change`, `net_minus_international`, `assumed_zero`, or `last_value_adjusted_for_age_structure` |
| `source`             | `census_pep` if observed, else `popfc_launch` |
| `vintage`            | Publisher's vintage if observed; `<components vintage>+<totals vintage>` if filled |
| `notes`              | Plain-language account of each filled value |

Under Vintage 2025 every row is `observed`.

### `launch_component_coverage.parquet` (Notebook 08) — COMPONENT_COVERAGE_COLUMNS

Latest published year of each component of change, one row per
(county, measure, source).

| Column               | Description |
|----------------------|-------------|
| `geoid`, `geography` | County (plus the state row `36000`) |
| `measure`            | `births` / `deaths` / `domestic_mig` / `international_mig` / `net_mig` |
| `source`             | `census_pep` / `nysdoh_vital` |
| `vintage`            | Vintage of the latest published year |
| `latest_year`        | Latest year that source publishes for the measure |
| `launch_year`        | Forecast launch year |
| `covers_launch_year` | True if `latest_year >= launch_year` |
| `launch_value`       | Published value for the year ending at the launch date (null if not covered) |

Under Vintage 2025 every Census PEP component covers 2025. NYSDOH
births stop at 2023 and NYSDOH deaths at 2021.

### `town_forecasts.parquet` (Notebook 09) — HP_PROJECTION_COLUMNS + 2 cols

5-year-cadence Hamilton-Perry projections for Washington's 17 towns,
from the town launch year (2025) to 2050. At the launch year every
town's total equals the Census Bureau's published estimate.

| Column                | Type            | Description |
|-----------------------|-----------------|-------------|
| `geoid`               | string          | 10-char FIPS (state + county + MCD) |
| `geography`           | string          | Town name |
| `year`                | Int64           | Calendar year (2025, 2030, …, 2050) |
| `sex`                 | string          | `M` / `F` |
| `age_band_start`      | Int64           | 0, 5, 10, …, 85 |
| `age_band_end`        | Int64           | 4, 9, …, 84, 199 (sentinel for 85+) |
| `population`          | nullable Float64 | Projected pop |
| `scenario`            | string          | `baseline` / `low` / `high` |
| `projection_vintage`  | string          | `hp_v4_launch` |
| `constraint_factor`   | Float64         | Placeholder (1.0); IPF factors vary by cell |
| `constraint_applied`  | bool            | True: every year is fitted to the county's age × sex population (published at launch, forecast after) |

### `town_launch_population.parquet` (Notebook 09) — TOWN_LAUNCH_COLUMNS

Launch-year population by sex and 5-year age band for Washington's 17
towns, with per-row provenance. Built by
`popfc.launch_towns.build_town_launch_population`. 612 rows.

| Column               | Description |
|----------------------|-------------|
| `geoid`, `geography` | Town (10-char FIPS) and name |
| `year`               | Launch year (July 1) |
| `sex`, `age_band_start`, `age_band_end` | Cell (`age_band_end` 199 = 85+) |
| `population`         | The value the town forecast launches from |
| `value_status`       | `estimated` (ACS structure aged to the launch year) or `controlled` (ACS already centered on the launch year) |
| `method`             | e.g. `acs_structure_aged_3yr_fitted_to_town_total_and_county_agesex` |
| `raw_population`     | Value after blending and ageing, before fitting to published totals |
| `special_population` | Part of `population` and `raw_population` that is state prisoners (zero outside Fort Ann) |
| `control_total`      | Published town total the town's cells sum to |
| `control_source`, `control_vintage` | e.g. `census_pep`, `v2025_subest` |
| `detail_year`, `detail_source`, `detail_vintage` | ACS structure we started from: center year, `census_acs5`, `acs5_2020_2024` |
| `source`, `vintage`  | `popfc_launch`; `<ACS vintage>+<totals vintage>` |
| `notes`              | Plain-language account; includes a caution when the published total is more than 10% from the pre-fit total |

### `town_launch_summary.parquet` (Notebook 09) — TOWN_LAUNCH_SUMMARY_COLUMNS

One row per town: `population`, `raw_total`, `special_total` (state
prisoners), `control_total`, `control_factor` (published total over
pre-fit total, both without prisoners), status, method, sources, and
`notes`. 17 rows.

### `subcounty_decennial_agesex.parquet` (`scripts/build_decennial_subcounty_history.py`)

2010 and 2020 Census population by sex and 5-year age band for every NY
county subdivision (table P12). Used by Notebook 13 §7 as the yardstick
for the town launch. 73,656 rows; sums equal the published town totals.

| Column | Description |
|--------|-------------|
| `state_fips`, `county_fips`, `geoid`, `geography` | County subdivision |
| `year` | 2010 or 2020 (April 1) |
| `sex`, `age_band_start`, `age_band_end` | Cell |
| `population` | Count |
| `source`, `vintage`, `notes` | `census_decennial`, `dec2010` / `dec2020` |

Coverage: 11,016 rows (17 towns × 3 scenarios × 6 years × 2 sexes × 18 bands).

------------------------------------------------------------------------

## `data_final/` — exports

These files are stripped-down, schema-stable artifacts for analysts
who want to consume the forecast without setting up the codebase.
Produced by `popfc.reporting.export.write_final_exports()` (called
from Notebook 10).

### `summary_headline.csv`

One row per scenario.

| Column                  | Description |
|-------------------------|-------------|
| `scenario`              | `baseline` / `low` / `high` |
| `<launch year>`, `2030`, `2040`, `2050` | Washington County total population at each key year (launch year is 2025 under Vintage 2025) |
| `pct_change_<launch year>_2050`  | Percentage change |

### `town_launch_summary.csv`, `town_launch_population.csv`

CSV copies of the two town launch parquets described under
`data_interim/`.

### `launch_summary.csv`, `launch_population.csv`, `launch_components.csv`, `launch_component_coverage.csv`

CSV copies of the four launch parquets described under `data_interim/`.
`launch_summary.csv` covers all 62 NY counties; the other three cover
Washington and the five validation counties.

### `international_migration_assumptions.csv`, `county_forecast_sensitivity.csv`, `mortality_calibration.csv`

CSV copies of `international_migration_assumptions.parquet`,
`county_forecasts_sensitivity.parquet`, and
`mortality_calibration.parquet` (see above).

### `washington_history.csv`

Annual reconciled population for Washington County, 2000-2025.

| Column | Description |
|--------|-------------|
| `year` | Calendar year |
| `population` | Total |
| `source`, `kind`, `vintage`, `rule` | Provenance — which series we used |

### `washington_components.csv`

Components of change for Washington, wide-format (one row per year ×
vintage, columns for each measure).

### `county_forecast_totals.csv`

| Column      | Description |
|-------------|-------------|
| `geoid`     | 5-char FIPS |
| `geography` | County name |
| `year`      | 2024-2050 |
| `scenario`  | `baseline` / `low` / `high` |
| `population`| Total population |

Covers the 6 cohort counties.

### `county_forecast_agesex.parquet`

Same as `county_forecasts.parquet` but limited to the cohort counties.
Parquet only — too wide for CSV at age × sex × year × scenario.

### `town_forecast_totals.csv`

| Column      | Description |
|-------------|-------------|
| `geoid`     | 10-char FIPS |
| `geography` | Town name |
| `year`      | 2025, 2030, …, 2050 |
| `scenario`  | `baseline` / `low` / `high` |
| `population`| Total |

### `town_forecast_agesex.parquet`

Full town × age-band × sex × year × scenario detail. Parquet only.
