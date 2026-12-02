"""Export interim/forecast parquets into a clean `data_final/` set.

Phase-5 cleanup: take the pipeline outputs in `data_interim/` and write a
small number of human-friendly artifacts (CSV + parquet) into
`data_final/` that downstream consumers can use without needing the
codebase or the full historical data.

Outputs written by `write_final_exports()`:

| File                              | What it contains                       |
|-----------------------------------|----------------------------------------|
| `washington_history.csv`          | reconciled annual pop, Washington 2000-present |
| `washington_components.csv`       | components of change, Washington       |
| `county_forecast_totals.csv`      | year × scenario × geoid totals (cohort)|
| `county_forecast_agesex.parquet`  | full age × sex forecast (cohort), parquet only — too wide for CSV |
| `town_forecast_totals.csv`        | year × scenario × MCD totals, Washington |
| `town_forecast_agesex.parquet`    | full age-band × sex × scenario, towns  |
| `summary_headline.csv`            | one-row-per-scenario headline numbers  |
| `launch_summary.csv`              | launch-year total + provenance, all 62 NY counties |
| `launch_population.csv`           | launch-year age × sex + per-row provenance (cohort) |
| `town_launch_summary.csv`         | launch-year total + provenance, 17 Washington towns |
| `town_launch_population.csv`      | launch-year age-band × sex + per-row provenance, 17 Washington towns |
| `launch_components.csv`           | births, deaths, migration by year, each value observed / controlled / estimated (cohort) |
| `launch_component_coverage.csv`   | latest published year per component of change (cohort) |
| `international_migration_assumptions.csv` | net international migration assumed per county, year, and scenario, with the national level and county share behind it (cohort) |
| `county_forecast_sensitivity.csv` | county totals by year with one assumption changed at a time (cohort) |
| `mortality_calibration.csv`       | each county's death rates relative to the state schedule, and the published deaths behind them (all 62 NY counties) |

Counties exported: Washington plus the 5 validation-cohort counties.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from popfc.paths import DATA_FINAL, DATA_INTERIM, FULL_FIPS

# Validation cohort (same as Notebook 08).
VALIDATION_COHORT: dict[str, str] = {
    FULL_FIPS: "Washington",
    "36091": "Saratoga",
    "36113": "Warren",
    "36083": "Rensselaer",
    "36031": "Essex",
    "36021": "Columbia",
}


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_washington_history(out_dir: Path) -> Path:
    """Reconciled annual Washington population (full coverage from reconciliation parquet)."""
    src = pd.read_parquet(DATA_INTERIM / "population_reconciled.parquet")
    wash = (
        src[src["geoid"] == FULL_FIPS]
        [["year", "population", "source", "kind", "vintage", "rule"]]
        .sort_values("year")
        .reset_index(drop=True)
    )
    path = out_dir / "washington_history.csv"
    wash.to_csv(path, index=False)
    return path


def write_washington_components(out_dir: Path) -> Path:
    """Components of change (births, deaths, migration) for Washington."""
    src = pd.read_parquet(DATA_INTERIM / "county_components.parquet")
    wash = src[src["geoid"] == FULL_FIPS].copy()
    wide = wash.pivot_table(
        index=["geoid", "year", "vintage"],
        columns="measure",
        values="value",
        aggfunc="first",
    ).reset_index()
    path = out_dir / "washington_components.csv"
    wide.to_csv(path, index=False)
    return path


def write_county_forecast_totals(
    out_dir: Path,
    cohort: Iterable[str] = VALIDATION_COHORT.keys(),
) -> Path:
    """Year × scenario × geoid total population, cohort counties only."""
    src = pd.read_parquet(DATA_INTERIM / "county_forecasts.parquet")
    sub = src[src["geoid"].isin(list(cohort))].copy()
    totals = (
        sub.groupby(["geoid", "geography", "year", "scenario"])["population"]
        .sum()
        .reset_index()
        .sort_values(["geoid", "scenario", "year"])
    )
    path = out_dir / "county_forecast_totals.csv"
    totals.to_csv(path, index=False)
    return path


def write_county_forecast_agesex(
    out_dir: Path,
    cohort: Iterable[str] = VALIDATION_COHORT.keys(),
) -> Path:
    """Full age × sex × year × scenario forecast for the cohort, parquet."""
    src = pd.read_parquet(DATA_INTERIM / "county_forecasts.parquet")
    sub = src[src["geoid"].isin(list(cohort))].copy()
    path = out_dir / "county_forecast_agesex.parquet"
    sub.to_parquet(path, index=False)
    return path


def write_town_forecast_totals(out_dir: Path) -> Path:
    """Year × scenario × MCD total population, Washington."""
    src = pd.read_parquet(DATA_INTERIM / "town_forecasts.parquet")
    totals = (
        src.groupby(["geoid", "geography", "year", "scenario"])["population"]
        .sum()
        .reset_index()
        .sort_values(["geoid", "scenario", "year"])
    )
    path = out_dir / "town_forecast_totals.csv"
    totals.to_csv(path, index=False)
    return path


def write_town_forecast_agesex(out_dir: Path) -> Path:
    """Full age-band × sex × year × scenario forecast for Washington towns."""
    src = pd.read_parquet(DATA_INTERIM / "town_forecasts.parquet")
    path = out_dir / "town_forecast_agesex.parquet"
    src.to_parquet(path, index=False)
    return path


def write_summary_headline(out_dir: Path) -> Path:
    """One-row-per-scenario headline: Washington pop at key years + decline %."""
    county = pd.read_parquet(DATA_INTERIM / "county_forecasts.parquet")
    wash = (
        county[county["geoid"] == FULL_FIPS]
        .groupby(["scenario", "year"])["population"]
        .sum().reset_index()
    )
    pv = wash.pivot_table(index="scenario", columns="year", values="population")
    base_year = int(pv.columns.min())  # forecast base year — first year in the data
    key_years = [y for y in (base_year, 2030, 2040, 2050) if y in pv.columns]
    out = pv[key_years].round(0).astype(int).reset_index()
    if base_year in pv.columns and 2050 in pv.columns:
        out[f"pct_change_{base_year}_2050"] = (
            100.0 * (pv[2050] / pv[base_year] - 1)
        ).round(2).to_numpy()
    path = out_dir / "summary_headline.csv"
    out.to_csv(path, index=False)
    return path


def write_launch_summary(out_dir: Path) -> Path:
    """Launch-year total, status, and source vintages for every NY county."""
    src = pd.read_parquet(DATA_INTERIM / "launch_summary.parquet")
    path = out_dir / "launch_summary.csv"
    src.to_csv(path, index=False)
    return path


def write_launch_population(
    out_dir: Path, cohort: Iterable[str] = VALIDATION_COHORT
) -> Path:
    """Launch-year age × sex population with per-row provenance (cohort)."""
    src = pd.read_parquet(DATA_INTERIM / "launch_population.parquet")
    src = src[src["geoid"].isin(list(cohort))]
    path = out_dir / "launch_population.csv"
    src.to_csv(path, index=False)
    return path


def write_town_launch_summary(out_dir: Path) -> Path:
    """Launch-year total, status, and source vintages for every Washington town."""
    src = pd.read_parquet(DATA_INTERIM / "town_launch_summary.parquet")
    path = out_dir / "town_launch_summary.csv"
    src.to_csv(path, index=False)
    return path


def write_town_launch_population(out_dir: Path) -> Path:
    """Launch-year age-band × sex population per town with per-row provenance."""
    src = pd.read_parquet(DATA_INTERIM / "town_launch_population.parquet")
    path = out_dir / "town_launch_population.csv"
    src.to_csv(path, index=False)
    return path


def write_launch_components(
    out_dir: Path, cohort: Iterable[str] = VALIDATION_COHORT
) -> Path:
    """Components of change through the launch year, with status (cohort)."""
    src = pd.read_parquet(DATA_INTERIM / "launch_components.parquet")
    src = src[src["geoid"].isin(list(cohort))]
    path = out_dir / "launch_components.csv"
    src.to_csv(path, index=False)
    return path


def write_launch_component_coverage(
    out_dir: Path, cohort: Iterable[str] = VALIDATION_COHORT
) -> Path:
    """Latest published year of each component of change (cohort)."""
    src = pd.read_parquet(DATA_INTERIM / "launch_component_coverage.parquet")
    src = src[src["geoid"].isin(list(cohort))]
    path = out_dir / "launch_component_coverage.csv"
    src.to_csv(path, index=False)
    return path


def write_international_assumptions(out_dir: Path) -> Path:
    """Net international migration assumed per county, year, and scenario."""
    src = pd.read_parquet(DATA_INTERIM / "international_migration_assumptions.parquet")
    path = out_dir / "international_migration_assumptions.csv"
    src.to_csv(path, index=False)
    return path


def write_county_forecast_sensitivity(out_dir: Path) -> Path:
    """County totals by year with one assumption changed at a time."""
    src = pd.read_parquet(DATA_INTERIM / "county_forecasts_sensitivity.parquet")
    path = out_dir / "county_forecast_sensitivity.csv"
    src.assign(population=src["population"].round(1)).to_csv(path, index=False)
    return path


def write_mortality_calibration(out_dir: Path) -> Path:
    """Scale applied to the state survival schedule per county, with the deaths behind it."""
    src = pd.read_parquet(DATA_INTERIM / "mortality_calibration.parquet")
    path = out_dir / "mortality_calibration.csv"
    src.to_csv(path, index=False)
    return path


def write_final_exports(out_dir: Path | None = None) -> dict[str, Path]:
    """Run every export and return a dict of {name: path}."""
    out_dir = _ensure_dir(Path(out_dir) if out_dir is not None else DATA_FINAL)
    return {
        "washington_history":          write_washington_history(out_dir),
        "washington_components":       write_washington_components(out_dir),
        "county_forecast_totals":      write_county_forecast_totals(out_dir),
        "county_forecast_agesex":      write_county_forecast_agesex(out_dir),
        "town_forecast_totals":        write_town_forecast_totals(out_dir),
        "town_forecast_agesex":        write_town_forecast_agesex(out_dir),
        "summary_headline":            write_summary_headline(out_dir),
        "launch_summary":              write_launch_summary(out_dir),
        "launch_population":           write_launch_population(out_dir),
        "town_launch_summary":         write_town_launch_summary(out_dir),
        "town_launch_population":      write_town_launch_population(out_dir),
        "launch_components":           write_launch_components(out_dir),
        "launch_component_coverage":   write_launch_component_coverage(out_dir),
        "international_assumptions":   write_international_assumptions(out_dir),
        "county_forecast_sensitivity": write_county_forecast_sensitivity(out_dir),
        "mortality_calibration":       write_mortality_calibration(out_dir),
    }
