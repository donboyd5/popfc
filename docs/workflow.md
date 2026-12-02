# Workflow — how to build the county forecasts (and eventually the towns)

This is the operating manual for actually producing forecasts with this project. It complements [planning.md](planning.md) (project goals and phase status) and [../CLAUDE.md](../CLAUDE.md) (project rules).

If you came here asking "do I run a script or open each notebook?" — the short answer is: **today, you open each notebook in order; eventually we'll wrap them in a `make run-all`-style script.** The notebooks are deterministic and idempotent — re-running 03 produces byte-identical output to the previous run — so a script is just a thin wrapper.

------------------------------------------------------------------------

## The build pipeline at a glance

```
                  ┌────────────────────────────────────────────┐
                  │              data_raw/ (input)             │
                  └────────────────────────────────────────────┘
                                       │
       ┌───────────────┬───────────────┼───────────────┬──────────────┐
       ▼               ▼               ▼               ▼              ▼
  Census PEP       NYSDOL         CDC bridged       NCHS         Cornell PAD
  (counts +     (1970-2025)      (Wash 1990-       (life          (benchmark)
  components)                       2020)         tables)
       │               │               │               │              │
       ▼               ▼               ▼               ▼              ▼
  ┌───────────────────────────────────────────────────────────────────────┐
  │  Loaders in src/popfc/data/*.py emit canonical long-format frames     │
  │  (POP_LONG, COMPONENTS_LONG, AGESEX_LONG, LIFE_TABLE)                  │
  └───────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
  Notebook 01 → population_reconciled.parquet      (single authoritative pop series)
  Notebook 02 → county_components.parquet           (births/deaths/migration)
  Notebook 03 → county_agesex.parquet               (age × sex detail for CCM)
  Notebook 04 → life_tables.parquet                 (NCHS + USALEEP stack)
                + ACS B01001/B07001/B06001 caches under data_raw/acs/
  Notebook 05 → asfr.parquet                        (scaled fertility rates)
  Notebook 06 → survival_rates.parquet              (single-year Sx from life table)
  Notebook 07 → net_migration_rates.parquet         (domestic rates m(x, sex), 20-year window)
              → international_migration_history.parquet (county + US, 2001 to launch year)
                                       │
                                       ▼
  Notebook 08 → launch_population.parquet           (launch year = latest published
                                                     county total, with provenance)
              → county_forecasts.parquet            (CCM run launch year → 2050,
                                                     low/base/high × 6 counties)
                                       │
                                       ▼
  Notebook 09 → town_forecasts.parquet              (Hamilton-Perry per MCD,
                                                     constrained to county totals,
                                                     17 Washington towns, launched from
                                                     published 2025 town totals → 2050,
                                                     5-year cadence)
                                       │
                                       ▼
  Notebook 10 → data_final/*                        (clean CSV + parquet exports
                                                     for downstream consumers;
                                                     headline charts + decomposition)
```

Each notebook lives at `notebooks/<NN>_<name>.ipynb` and has a companion `notebooks/_build_<NN>_<name>.py` that **regenerates** the notebook from a Python script. The regeneration is one-way: edit `_build_*.py`, run it, then re-execute the notebook. This keeps the notebook contents diff-friendly in git (stripped outputs via nbstripout).

------------------------------------------------------------------------

## End-to-end run from scratch

Assuming the project is set up (see "First-time setup" below):

```bash
cd ~/Documents/code_projects/popfc
source .venv/bin/activate
export CENSUS_API_KEY=<your-key>   # only needed if you'll re-pull ACS

# Refresh raw data (optional; skips files already cached)
python -m popfc.data.download

# Run the pipeline. Each command takes ~5-60 seconds.
for nb in 01_population_reconciliation 02_components_audit \
          03_age_sex_audit 04_external_data \
          05_fertility 06_mortality 07_migration \
          08_county_forecast 09_town_forecast 10_final_summary; do
  jupyter nbconvert --to notebook --execute "notebooks/${nb}.ipynb" \
                     --output "${nb}.ipynb"
done

# Verify everything is green.
pytest -q
```

That's it. The headline outputs are:

- `data_interim/population_reconciled.parquet` — historical population
- `data_interim/county_components.parquet`     — historical components of change
- `data_interim/county_agesex.parquet`         — historical age × sex
- `data_interim/launch_population.parquet`     — launch-year age × sex with per-row provenance
- `data_interim/county_forecasts.parquet`      — county projections, launch year (2025) → 2050
- `data_interim/town_launch_population.parquet` — town launch-year age band × sex with per-row provenance
- `data_interim/town_forecasts.parquet`        — Washington town projections, launch year (2025) → 2050
- `data_final/*`                                — cleaned CSV+parquet exports for downstream use (Notebook 10)

For consumers who don't need the full pipeline, `data_final/` is the
entry point — `summary_headline.csv`, `county_forecast_totals.csv`,
`town_forecast_totals.csv`, plus the full-detail age × sex parquets.
Column descriptions live in [`docs/data_dictionary.md`](data_dictionary.md).

------------------------------------------------------------------------

## Notebook reference card

Every notebook has the same five-section structure: load → transform → diagnostic plots → QA assertions → save. Below is what each one specifically does.

### 01 — Population reconciliation

**Reads:** raw Census PEP (3 vintages) + NYSDOL annual estimates
**Writes:** `population_all_sources.parquet`, `population_reconciled.parquet`
**Decides:** for each (county, year) which source is authoritative.
**Every retained value is a July 1 estimate**, including the decennial
years 2000/2010/2020 — we do *not* mix April-1 census enumerations into
the otherwise July-1 series (that would create a ~3-month phase shift
at each decade boundary). The April-1 decennial counts are loaded into
`population_all_sources.parquet` for QA / cross-check but never enter
the reconciled series. The rule:
- **2000-2019**: NYSDOL July-1 intercensal estimate (continuous through
  the 2000 and 2010 decennials).
- **2020+**: Census PEP July-1 postcensal estimate, latest vintage
  (covers the 2020 decennial as the base of the postcensal series).

### 02 — Components audit

**Reads:** Census PEP components + Notebook 01's reconciled totals
**Writes:** `county_components.parquet`
**Verifies:** the demographic identity Pop(t) = Pop(t-1) + Births - Deaths + NetMig + Residual.
Cross-checks PEP counts against PEP rate-reconstruction.

### 03 — Age/sex audit

**Reads:** CDC Bridged-Race + Census SYA
**Writes:** `county_agesex.parquet`
**Quantifies:** the 2020 bridged-vs-unbridged methodology seam (~0.8% in
Washington).

### 04 — External data quick-look

**Reads:** ACS via API (cached) + NCHS life tables + NYS DOCCS state
prison counts (data.ny.gov, cached)
**Writes:** `life_tables.parquet`, `special_population.parquet`
**Diagnostic:** ACS county totals vs reconciled PEP at the 5-year midpoint;
quick looks at foreign-born share, mover share, age structure; state
prison population against the Census Bureau's group-quarters estimates.
Rerunning this notebook rewrites `life_tables.parquet`, so rerun 05 and
06 after it.

### 05 — Fertility prep

**Reads:** `county_components.parquet`, `population_reconciled.parquet`,
`county_agesex.parquet`
**Writes:** `asfr.parquet`
**Method:** scale NCHS 2023 national ASFR schedule to match observed
total births per county-year. The age pattern is national; the level is
local.

### 06 — Mortality prep

**Reads:** `life_tables.parquet`
**Writes:** `survival_rates.parquet`
**Method:** turn the NY state 2022 life table into single-year survival
rates (S(x)=L(x+1)/L(x), boundary at age 100 via Preston's combined formula).

### 07 — Migration prep

**Reads:** `county_agesex.parquet`, `life_tables.parquet`,
`special_population.parquet`, Census components of change (Vintages
2009, 2020, 2025), the Census 2023 national projection of net
international migration, and the NCHS bridged-race files (to build the
1990-2025 history)
**Writes:** `county_agesex_history.parquet`,
`international_migration_history.parquet`,
`international_age_pattern.parquet`, `survival_rates_county.parquet`,
`mortality_calibration.parquet`, `net_migration_rates.parquet`,
`net_migration_rates_alternatives.parquet`, `migration_by_year.parquet`
**Method:** builds each county's net international migration per year
and spreads it by a national age pattern; scales the state survival
schedule to each county's published deaths (§2b: once over the window,
for measuring migration, and once over the last three years, for the
forecast); then measures **domestic** migration rates by the residual
method, pooled over the 20 year-pairs before the launch year, on the
population without state prisoners and without that year's
international migrants. §3a shows migrants by year;
§3b shows what removing prisoners changes; §4 checks the rates.

### 08 — County forecast

**Reads:** `survival_rates_county.parquet`, asfr, net_mig, `county_agesex.parquet`,
`population_reconciled.parquet`, `county_components.parquet`,
`special_population.parquet`
**Writes:** `county_forecasts.parquet`, `launch_population.parquet`,
`launch_summary.parquet`, `launch_components.parquet`,
`launch_component_coverage.parquet`,
`international_migration_assumptions.parquet`,
`county_forecasts_sensitivity.parquet`
**Method:** sets the launch year to the latest year with a published
county total, builds the launch population with `popfc.launch` (footed
to that total, every value labeled observed / controlled / estimated),
sets the state prison population aside (§1a), then runs the
cohort-component engine in `popfc.models.cohort_component` on the rest
for Washington + 5 validation counties to 2050 under three scenarios
(low / baseline / high), and adds the prison population back at its
launch-year level. Each scenario sets fertility, domestic migration
(§2a: the county's 20-year average, worst, and best five-year
stretch), and international migration (§2b: a national level times
the county's share; the constants at the top of the notebook set the
level). §5c changes one assumption at a time. §7a checks that forecast
deaths join the published deaths. Overlays the Cornell PAD benchmark. Stops if a
Census PEP component of change does not reach the launch year.

### 09 — Town forecast

**Reads:** ACS B01001 for Washington MCDs (cached), `town_agesex_history.parquet`,
`town_total_pop_history.parquet` (published town totals),
`launch_population.parquet`, `county_forecasts.parquet`
**Writes:** `town_forecasts.parquet`, `town_launch_population.parquet`,
`town_launch_summary.parquet`
**Method:** sets the town launch year to the latest year with a published
total for every town (it must equal the county launch year). Builds the
launch population with `popfc.launch_towns`: ACS 2020-2024 structure,
blended toward the county structure, aged three years, fitted to the
published town totals and the county's published age × sex population.
Fort Ann's state prisoners are set aside throughout and added back at
the launch-year count. Then Hamilton-Perry per town with multi-vintage cohort-change ratios
(capped at `(0.85, 1.20)`, shrunk toward the county) and a shrunk
child-woman ratio, at 5-year cadence (2025, 2030, ..., 2050). At each
forecast year an IPF column constraint makes the towns sum to the county
forecast in every sex × age band, under each scenario.

### 10 — Final summary

**Reads:** every `data_interim/*` parquet
**Writes:** every `data_final/*` artifact (via
`popfc.reporting.export.write_final_exports`); no new interim file.
**Content:** headline trajectory under three scenarios with Cornell PAD
overlay; cohort context (Washington vs five neighbors); decomposition
of decline into natural change vs net migration; age pyramid 2024 vs
2050; per-town table and trajectory chart; town shares of county. Last
cell regenerates `data_final/`.

### 14 — County back-test (standalone; not in `make run-all`)

**Reads:** `county_agesex.parquet`, `population_reconciled.parquet`,
`special_population.parquet`, `life_tables.parquet`,
`county_forecasts.parquet`; NCHS bridged-race files and the Census
intercensal age file (fetched on first run, about 135 MB)
**Writes:** `county_agesex_history.parquet`,
`county_backtest_totals.parquet`, `county_backtest_age_error.parquet`,
`notebooks/figures/backtest_*.png`
**Method:** launches the county method from every year 1995-2024 for
all 62 counties with migration windows of 5, 10, 15, and 20 years, and
scores each forecast against published totals and age structure. Also
projects Washington County from 2025 under each window. Run it after
`make run-all`:
`.venv/bin/jupyter nbconvert --to notebook --execute notebooks/14_county_backtest.ipynb --output 14_county_backtest.ipynb`

------------------------------------------------------------------------

## Dependencies between notebooks

The notebooks form a DAG. If you re-run an upstream one, you'll want
to re-run everything downstream. The dependencies are:

```
01 ──► 02 ──► 05 ──┐
              │     │
              ▼     │
03 ──────────────────┼──► 08 ──► 09 ──► 10
              │     │
04 ──► 06 ────┘     │
   │                │
   └───► 07 ────────┘
   │
   └─── (ACS pulls) ──► 09 directly (B01001 MCD)
```

Practically:

- Refreshing raw data → re-run 01, 02, 03, 04 (then everything downstream)
- A newer ACS vintage → re-run 04 (and 09, which reads ACS for MCDs directly)
- A newer NCHS life table → re-run 04, 06, 07, 08, 09
- Changing forecast scenarios → re-run 08, 09, 10
- Changing the town-level CCR cap → re-run 09 and 10
- Re-exporting `data_final/` only → re-run 10 (or
  `python -c 'from popfc.reporting.export import write_final_exports; write_final_exports()'`)

------------------------------------------------------------------------

## Refreshing raw inputs

Raw files live under `data_raw/<source>/`. Every refreshable source is
registered in `src/popfc/data/download.py`:

```bash
# See what's registered
python -m popfc.data.download --list

# Refresh one source
python -m popfc.data.download --source nchs_us_lt_2023_total

# Refresh everything (skips files already present)
python -m popfc.data.download

# Force re-fetch even if cached
python -m popfc.data.download --force
```

NCHS files are stable URLs (NVSR FTP). ACS pulls require
`CENSUS_API_KEY` in the environment.

To pull a newer NCHS vintage: update `LATEST_ACS5_YEAR` in
`src/popfc/data/acs.py` (one line) for ACS, or change the
`DEFAULT_*` paths in `src/popfc/data/nchs.py` for NCHS life tables.
The `download.py` registry also needs the new URL added.

### How ACS data is fetched

We talk to the Census Data API directly via a hand-rolled wrapper at
`src/popfc/data/acs.py` — no third-party package (`cenpy`, `census`,
`pyacs`). Per ACS table group request, we:

1. Build a URL like `https://api.census.gov/data/{year}/acs/acs5?get=group({group})&for={geography}&in={parent_filter}&key={CENSUS_API_KEY}`.
2. Fetch JSON; cache to `data_raw/acs/{year}/{group}_{geo_spec}.json` so
   subsequent loads are zero-network.
3. Parse via `load_acs5_group(group, year, geography=...)` which returns
   a tidy DataFrame with one row per (geoid × variable).

We keep this thin (no third-party package) so the cache strategy and
geography-filter logic stay visible. The variable metadata for every
year is also cached as `_variables.json` so we can look up column
descriptions without re-hitting the API.

### NYSDOL "data publication date" vs retrieval date

NYSDOL files in `data_raw/nysdol/` use the filename convention
`Annual_..._beginning_1970_d<YYYYMMDD>_r<YYYYMMDD>.csv` where:
- `d<YYYYMMDD>` is when data.ny.gov last refreshed the dataset
  (Socrata `rowsUpdatedAt`)
- `r<YYYYMMDD>` is when we ran `python -m popfc.data.download`

The `vintage` column in parquet outputs uses the data-publication date:
`nysdol_2026-04-01`, not the retrieval date. So "the same vintage" means
"the same upstream data," regardless of when we last fetched.

------------------------------------------------------------------------

## When you want to add a new analytical scenario

Today the forecast knobs are two scalar multipliers (ASFR and net
migration). To add a scenario:

1. Edit `SCENARIOS` in `notebooks/_build_08_county_forecast.py`.
2. Regenerate the notebook: `python notebooks/_build_08_county_forecast.py`.
3. Re-execute the notebook.

To add a more expressive scenario (time-varying paths, age-specific
overrides), you'd extend `project_one_county()` in
`src/popfc/models/cohort_component.py` first — currently it accepts
only scalar multipliers.

------------------------------------------------------------------------

## When you want to add new counties or change the cohort

Edit the `COHORT` dict at the top of Notebook 08 (and 01, 02, 03, 07 if
you want the diagnostic plots to include them). The engine is
county-agnostic; the only constraint is that the county appears in
`asfr.parquet`, `net_migration_rates.parquet`, and the base-year
age/sex frame.

Currently the loaders are all statewide-by-default (per CLAUDE.md rule
1), so any of the 62 NY counties is automatically available — no data
changes needed.

------------------------------------------------------------------------

## Phase 4 — town forecasts (delivered in Notebook 09)

Hamilton-Perry projector applied to each of Washington's 17 towns,
launched from the published town totals and constrained to the
Notebook 08 county forecast under each scenario. Outputs are at 5-year
cadence (2025, 2030, ..., 2050).

For very small towns (Putnam at 540, Dresden at 551, Hampton at
1,145), ACS sampling noise produces noisy per-cohort CCRs that can
compound to implausible projections. The default `[0.5, 2.0]` cap on
CCRs prevents the worst runaways; tighter caps `[0.7, 1.5]` further
dampen at the cost of more conservative town-to-town variation.

Possible refinements not in v1:
- IPF constraint (match county age × sex marginals, not just total)
- Use county-level CCRs as a fallback when town CCRs hit the cap
- Multiple ACS vintages averaged for a smoother baseline
- Town-level cohort-component model where sub-county vital stats
  exist (e.g., NYSDOH births by sub-county place if pulled later)

------------------------------------------------------------------------

## First-time setup (already done, but for reference)

```bash
cd ~/Documents/code_projects/popfc
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
python -m ipykernel install --user --name popfc --display-name "Python (popfc)"
mkdir -p data_raw data_interim data_final
python -m popfc.data.download          # fetch the automated sources
pytest -q                              # confirms install
```

------------------------------------------------------------------------

## When something breaks

The notebooks are deterministic — same inputs, same outputs. If a
notebook starts failing where it previously worked, the most likely
causes are:

1. **A loader's input file changed**. Run `python -m popfc.data.download
   --list` to see what's cached vs missing. If you intentionally
   refreshed a file, re-run the affected downstream notebook(s).
2. **A schema constant moved**. The canonical schemas live in
   `src/popfc/data/_common.py` (POP_LONG, COMPONENTS_LONG, AGESEX_LONG,
   LIFE_TABLE) and `src/popfc/models/*.py` (SURVIVAL_RATES,
   ASFR_LONG, NET_MIGRATION_RATES, PROJECTION, HP_PROJECTION). Loaders'
   output frames must match these column orders exactly.
3. **The test suite catches almost all of this** —
   run `pytest -q` and follow the failures backward.

For real bugs, open a GitHub issue. The current list:
https://github.com/donboyd5/popfc/issues
