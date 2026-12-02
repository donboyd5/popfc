"""Centralized data-refresh registry.

Every loader in `popfc.data.*` reads from a file on disk under `data_raw/`.
This module documents and (where possible) automates how those files got
there, so refreshing to a newer vintage is a single command.

## Two kinds of sources

1. **URL-based** (NCHS NVSR life tables, NCHS USALEEP, possibly NYSDOL CSV
   updates): a known stable URL we can `curl` into place. The spec carries
   the URL + the target path.

2. **API-based** (Census ACS via `popfc.data.acs.load_acs5_group()`): the
   "URL" is constructed per call. The spec carries a callable that invokes
   the loader with `refresh=True`.

## Usage

    # From Python:
    from popfc.data.download import refresh_one, refresh_all, list_specs

    list_specs()                          # print the registry
    refresh_one("nchs_us_lt_2023_total")  # one file
    refresh_all()                         # everything

    # From the shell:
    python -m popfc.data.download --list
    python -m popfc.data.download --source nchs_us_lt_2023_total
    python -m popfc.data.download                # all

## Adding a new source

Append a `DownloadSpec` to `REGISTRY` (or register at import time from a
loader module). Each spec must have a stable `name` — that is the user-facing
identifier and should not change once published.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

# Note: `LATEST_ACS5_YEAR` lives in `popfc.data.acs`, not in `paths.py`. We
# import it lazily inside the ACS registration callables so this module stays
# importable even if acs.py changes its public surface.
from popfc.paths import ACS_DIR, CENSUS_DIR, IRS_DIR, NCHS_DIR, NYSDOL_DIR, PROJECT_ROOT


# ---------------------------------------------------------------------------
# Spec dataclass
# ---------------------------------------------------------------------------

@dataclass
class DownloadSpec:
    """One refreshable data file or loader call."""

    name: str
    target: Path                # absolute path of the file (or, for API
                                # specs, the cache file inside data_raw/<source>/)
    description: str
    source_url: str | None = None
    fetcher: Callable[["DownloadSpec", bool], None] | None = None
    # When the target filename varies between downloads (e.g., a date stamp),
    # supply an exists_check that returns True iff any acceptable copy is on
    # disk. Defaults to `target.exists()`.
    exists_check: Callable[["DownloadSpec"], bool] | None = None

    def exists(self) -> bool:
        if self.exists_check is not None:
            return self.exists_check(self)
        return self.target.exists()

    def refresh(self, force: bool = False) -> None:
        if self.fetcher is None:
            raise RuntimeError(f"{self.name}: no fetcher configured")
        self.fetcher(self, force)


# ---------------------------------------------------------------------------
# Generic URL fetcher
# ---------------------------------------------------------------------------

def _display_path(p: Path) -> str:
    """Format a path relative to PROJECT_ROOT when possible, else absolute."""
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def _http_get_to_file(
    spec: DownloadSpec,
    force: bool,
    *,
    timeout: int = 120,
) -> None:
    """Default fetcher: HTTP GET `spec.source_url` → `spec.target`."""
    if spec.exists() and not force:
        print(f"  [cached] {_display_path(spec.target)}")
        return
    if spec.source_url is None:
        raise RuntimeError(f"{spec.name}: HTTP fetcher requires a source_url")
    spec.target.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(spec.source_url, stream=True, timeout=timeout)
    resp.raise_for_status()
    with open(spec.target, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
    print(f"  [fetched] {_display_path(spec.target)}  "
          f"({spec.target.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

REGISTRY: dict[str, DownloadSpec] = {}


def register(spec: DownloadSpec) -> DownloadSpec:
    if spec.name in REGISTRY:
        raise ValueError(f"Duplicate DownloadSpec name: {spec.name}")
    REGISTRY[spec.name] = spec
    return spec


# ---------------------------------------------------------------------------
# Census PEP — county totals/components, single-year-of-age × sex, subcounty
# ---------------------------------------------------------------------------

_PEP_BASE = "https://www2.census.gov/programs-surveys/popest/datasets"

register(DownloadSpec(
    name="census_pep_v2025_county_alldata",
    target=CENSUS_DIR / "2020-plus" / "co-est2025-alldata.csv",
    description="Census PEP V2025 — county totals + components of change, 7/1/2020 to 7/1/2025",
    source_url=f"{_PEP_BASE}/2020-2025/counties/totals/co-est2025-alldata.csv",
    fetcher=_http_get_to_file,
))

register(DownloadSpec(
    name="census_pep_v2024_county_syasex_ny",
    target=CENSUS_DIR / "2020-plus" / "cc-est2024-syasex-36.csv",
    description="Census PEP V2024 — NY single-year-of-age × sex by county, 7/1/2020 to 7/1/2024",
    source_url=f"{_PEP_BASE}/2020-2024/counties/asrh/cc-est2024-syasex-36.csv",
    fetcher=_http_get_to_file,
))

register(DownloadSpec(
    name="census_pep_v2025_county_syasex_ny",
    target=CENSUS_DIR / "2020-plus" / "cc-est2025-syasex-36.csv",
    description="Census PEP V2025 — NY single-year-of-age × sex by county, 7/1/2020 to 7/1/2025",
    source_url=f"{_PEP_BASE}/2020-2025/counties/asrh/cc-est2025-syasex-36.csv",
    fetcher=_http_get_to_file,
))

register(DownloadSpec(
    name="census_pep_v2025_subcounty",
    target=CENSUS_DIR / "2020-plus" / "sub-est2025.csv",
    description="Census PEP V2025 — subcounty (incorporated places + MCDs) population, 7/1/2020 to 7/1/2025",
    source_url=f"{_PEP_BASE}/2020-2025/cities/totals/sub-est2025.csv",
    fetcher=_http_get_to_file,
))


# ---------------------------------------------------------------------------
# NYSDOL annual county estimates (Socrata)
#
# Filename convention encodes BOTH the data-publication date and our retrieval
# date so the vintage is unambiguous:
#   Annual_..._beginning_1970_d<YYYYMMDD>_r<YYYYMMDD>.csv
#   - d<YYYYMMDD> = data-publication date (Socrata `rowsUpdatedAt`)
#   - r<YYYYMMDD> = retrieval date (when we downloaded)
# `_derive_vintage` in nysdol.py reads the `d` date for the `vintage` column.
# ---------------------------------------------------------------------------

_NYSDOL_BASE_FILENAME = "Annual_Population_Estimates_for_New_York_State_and_Counties__Beginning_1970"
_NYSDOL_METADATA_URL = "https://data.ny.gov/api/views/krt9-ym2k.json"


def _nysdol_data_update_date() -> str:
    """Query data.ny.gov for the dataset's `rowsUpdatedAt` and return YYYYMMDD."""
    from datetime import datetime, timezone
    resp = requests.get(_NYSDOL_METADATA_URL, timeout=30)
    resp.raise_for_status()
    meta = resp.json()
    ts = meta.get("rowsUpdatedAt")
    if not ts:
        raise RuntimeError(
            f"data.ny.gov metadata missing rowsUpdatedAt: {_NYSDOL_METADATA_URL}"
        )
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y%m%d")


def _nysdol_existing() -> Path | None:
    """Latest NYSDOL CSV on disk, preferring the new format. None if none found."""
    # New format: ..._dYYYYMMDD_rYYYYMMDD.csv — sort puts most recent data-update last.
    new_fmt = sorted(NYSDOL_DIR.glob(f"{_NYSDOL_BASE_FILENAME}_d*_r*.csv"))
    if new_fmt:
        return new_fmt[-1]
    # Legacy format: ..._YYYYMMDD.csv — retrieval date only.
    legacy = sorted(NYSDOL_DIR.glob(f"{_NYSDOL_BASE_FILENAME}_*.csv"))
    return legacy[-1] if legacy else None


def _nysdol_fetcher(spec: DownloadSpec, force: bool) -> None:
    """Download NYSDOL annual estimates with both data-publication and retrieval dates in the filename."""
    existing = _nysdol_existing()
    if existing is not None and not force:
        print(f"  [cached] {_display_path(existing)}")
        return
    if spec.source_url is None:
        raise RuntimeError(f"{spec.name}: NYSDOL fetcher requires a source_url")
    from datetime import date
    data_update = _nysdol_data_update_date()
    retrieved = date.today().strftime("%Y%m%d")
    target = NYSDOL_DIR / f"{_NYSDOL_BASE_FILENAME}_d{data_update}_r{retrieved}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(spec.source_url, stream=True, timeout=120)
    resp.raise_for_status()
    with open(target, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
    print(f"  [fetched] {_display_path(target)}  "
          f"({target.stat().st_size:,} bytes)  "
          f"[data updated {data_update[:4]}-{data_update[4:6]}-{data_update[6:8]}]")


register(DownloadSpec(
    name="nysdol_annual_pop_county",
    # target is informational; the fetcher derives the real filename from the
    # data-update date returned by Socrata. exists_check accepts any prior copy.
    target=NYSDOL_DIR / f"{_NYSDOL_BASE_FILENAME}_d<YYYYMMDD>_r<YYYYMMDD>.csv",
    description="NYSDOL annual county/state population estimates (data.ny.gov krt9-ym2k); filename encodes data-publication date + retrieval date",
    source_url="https://data.ny.gov/api/views/krt9-ym2k/rows.csv?accessType=DOWNLOAD",
    fetcher=_nysdol_fetcher,
    exists_check=lambda _spec: _nysdol_existing() is not None,
))


# ---------------------------------------------------------------------------
# IRS SOI county-to-county migration (gross flows: inflow + outflow)
#
# Schema (per the 2022-2023 vintage Users Guide):
#   - countyinflow<YYZZ>.csv: who moved INTO each county
#       columns: y2_statefips, y2_countyfips, y1_statefips, y1_countyfips,
#                y1_state, y1_countyname, n1 (returns), n2 (exemptions), agi
#       y1 = origin (prior year), y2 = destination (current year)
#   - countyoutflow<YYZZ>.csv: who moved OUT of each county
#       columns: y1_statefips, y1_countyfips, y2_statefips, y2_countyfips,
#                y2_state, y2_countyname, n1, n2, agi
#
# n1 ≈ households, n2 ≈ individuals, agi in thousands of $.
# Age × sex detail is NOT available at county level — state-level files
# (stateinflow / stateoutflow, plus the 2223inmigall.csv age×AGI cross)
# carry that.
# ---------------------------------------------------------------------------

_IRS_VINTAGE_DEFAULT = "2223"  # 2022-2023 = latest as of 2026-05-26


def _irs_county_migration_spec(direction: str, vintage_tag: str) -> DownloadSpec:
    """Build a DownloadSpec for one IRS county migration file (inflow or outflow)."""
    assert direction in ("inflow", "outflow"), direction
    return DownloadSpec(
        name=f"irs_county_{direction}_{vintage_tag}",
        target=IRS_DIR / f"county{direction}{vintage_tag}.csv",
        description=(
            f"IRS SOI county-level migration {direction} ({vintage_tag[:2]}-{vintage_tag[2:]} tax years);"
            f" origin-destination flows with returns / exemptions / AGI"
        ),
        source_url=f"https://www.irs.gov/pub/irs-soi/county{direction}{vintage_tag}.csv",
        fetcher=_http_get_to_file,
    )


register(_irs_county_migration_spec("inflow", _IRS_VINTAGE_DEFAULT))
register(_irs_county_migration_spec("outflow", _IRS_VINTAGE_DEFAULT))


# ---------------------------------------------------------------------------
# NCHS NVSR life tables (URL-based, static)
# ---------------------------------------------------------------------------

_NVSR_BASE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR"

# US 2023 (NVSR 74-06)
for tbl_no, sex_tag in [("01", "total"), ("02", "male"), ("03", "female")]:
    register(DownloadSpec(
        name=f"nchs_us_lt_2023_{sex_tag}",
        target=NCHS_DIR / "life_tables" / f"us_2023_Table{tbl_no}.xlsx",
        description=f"NCHS US life table 2023, {sex_tag} (NVSR 74-06 Table {int(tbl_no)})",
        source_url=f"{_NVSR_BASE}/74-06/Table{tbl_no}.xlsx",
        fetcher=_http_get_to_file,
    ))

# NY 2022 state (NVSR 74-12)
for tbl_no, sex_tag in [("1", "total"), ("2", "male"), ("3", "female"), ("4", "se")]:
    register(DownloadSpec(
        name=f"nchs_ny_lt_2022_{sex_tag}",
        target=NCHS_DIR / "life_tables" / f"ny_2022_NY{tbl_no}.xlsx",
        description=(
            f"NCHS NY state life table 2022, {sex_tag} (NVSR 74-12 Table NY-{tbl_no})"
        ),
        source_url=f"{_NVSR_BASE}/74-12/NY{tbl_no}.xlsx",
        fetcher=_http_get_to_file,
    ))

# NCHS USALEEP NY (2010-2015 period)
_USALEEP_BASE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NVSS/USALEEP/CSV"
for letter, descr in [
    ("A", "life expectancy at birth by tract"),
    ("B", "abridged life table by tract"),
]:
    register(DownloadSpec(
        name=f"nchs_usaleep_ny_{letter.lower()}",
        target=NCHS_DIR / "usaleep" / f"NY_{letter}.csv",
        description=f"NCHS USALEEP NY File {letter} ({descr})",
        source_url=f"{_USALEEP_BASE}/NY_{letter}.CSV",
        fetcher=_http_get_to_file,
    ))


# ---------------------------------------------------------------------------
# ACS (API-based, via popfc.data.acs)
# ---------------------------------------------------------------------------

def _acs_fetcher_factory(
    group: str,
    geography: str,
    *,
    state_fips: str = "36",
    county_fips: str | None = None,
):
    """Build a fetcher that calls `load_acs5_group(...)` with refresh=True."""
    def fetch(spec: DownloadSpec, force: bool) -> None:
        # Late import to avoid the acs ↔ download module cycle.
        from popfc.data.acs import LATEST_ACS5_YEAR, load_acs5_group
        if spec.exists() and not force:
            print(f"  [cached] {_display_path(spec.target)}")
            return
        # refresh=True always re-pulls; load_acs5_group writes the JSON cache.
        load_acs5_group(
            group,
            year=LATEST_ACS5_YEAR,
            geography=geography,
            state_fips=state_fips,
            county_fips=county_fips,
            refresh=True,
        )
        print(f"  [fetched] {_display_path(spec.target)}")
    return fetch


# Register the canonical Phase-2 ACS tables. The target path mirrors what
# `load_acs5_group()` writes via its internal cache rule.
def _register_acs():
    from popfc.data.acs import LATEST_ACS5_YEAR
    year = LATEST_ACS5_YEAR
    base = ACS_DIR / str(year)
    for group in ("B01001", "B07001", "B06001"):
        # County-level (all NY counties)
        register(DownloadSpec(
            name=f"acs5_{year}_{group}_county",
            target=base / f"{group}_state36_county.json",
            description=f"ACS 5-yr {year-4}-{year} {group} at county level (NY)",
            fetcher=_acs_fetcher_factory(group, "county"),
        ))
        # MCD-level (statewide)
        register(DownloadSpec(
            name=f"acs5_{year}_{group}_mcd",
            target=base / f"{group}_state36_in_county_all_county_subdivision.json",
            description=f"ACS 5-yr {year-4}-{year} {group} at MCD level (NY)",
            fetcher=_acs_fetcher_factory(
                group, "county subdivision", county_fips="*",
            ),
        ))


_register_acs()


# ---------------------------------------------------------------------------
# NYS DOCCS state prison population (Socrata query, counted server-side)
# ---------------------------------------------------------------------------

def _nysdoccs_fetcher(spec: DownloadSpec, force: bool) -> None:
    from popfc.data.nysdoccs import download_under_custody
    if spec.exists() and not force:
        print(f"  [cached] {_display_path(spec.target)}")
        return
    download_under_custody(spec.target, force=True)
    print(f"  [fetched] {_display_path(spec.target)}  "
          f"({spec.target.stat().st_size:,} bytes)")


def _register_nysdoccs():
    from popfc.data.nysdoccs import UNDER_CUSTODY_PATH
    register(DownloadSpec(
        name="nysdoccs_under_custody",
        target=UNDER_CUSTODY_PATH,
        description="NYS DOCCS people under custody on March 31, by facility × sex × age, 2008+",
        source_url="https://data.ny.gov/d/55zc-sp6m",
        fetcher=_nysdoccs_fetcher,
    ))


_register_nysdoccs()


# ---------------------------------------------------------------------------
# County age history for the back-test (Notebook 14)
# ---------------------------------------------------------------------------

def _register_backtest_history():
    from popfc.data.census import CC_INTERCENSAL_URL, DEFAULT_CC_INTERCENSAL_2010_2020
    from popfc.data.nchs_bridged import BRIDGED_DIR, BRIDGED_FILES
    for spec in BRIDGED_FILES:
        register(DownloadSpec(
            name=f"nchs_bridged_{spec.filename.removesuffix('.zip').removesuffix('_txt').lower()}",
            target=BRIDGED_DIR / spec.filename,
            description=(
                f"NCHS bridged-race county population by sex and single year of age, "
                f"{min(y for y in spec.years if y)}-{max(y for y in spec.years if y)} ({spec.vintage})"
            ),
            source_url=spec.url,
            fetcher=lambda s, force: _http_get_to_file(s, force, timeout=600),
        ))
    register(DownloadSpec(
        name="census_pep_intercensal_2010_2020_county_agesex_ny",
        target=DEFAULT_CC_INTERCENSAL_2010_2020,
        description="Census intercensal 2010-2020 — NY county population by sex and 5-year age group",
        source_url=CC_INTERCENSAL_URL,
        fetcher=_http_get_to_file,
    ))


_register_backtest_history()


# ---------------------------------------------------------------------------
# International migration inputs (Notebook 07)
# ---------------------------------------------------------------------------

def _register_international():
    from popfc.data.census import (
        DEFAULT_PEP_2000_2009_COMPONENTS,
        PEP_2000_2009_COMPONENTS_URL,
    )
    from popfc.data.census_projections import DEFAULT_NP2023_NIM, NP2023_NIM_URL
    register(DownloadSpec(
        name="census_pep_v2009_county_alldata",
        target=DEFAULT_PEP_2000_2009_COMPONENTS,
        description="Census PEP Vintage 2009 — county totals and components of change, 2000-2009",
        source_url=PEP_2000_2009_COMPONENTS_URL,
        fetcher=_http_get_to_file,
    ))
    register(DownloadSpec(
        name="census_natproj_2023_nim_mid",
        target=DEFAULT_NP2023_NIM,
        description=(
            "Census 2023 National Population Projections — net international "
            "migration by sex and single year of age, main series"
        ),
        source_url=NP2023_NIM_URL,
        fetcher=_http_get_to_file,
    ))


_register_international()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_specs(stream=sys.stdout) -> None:
    """Print every registered DownloadSpec, grouped by source prefix."""
    name_w = max(len(s.name) for s in REGISTRY.values())
    for name in sorted(REGISTRY):
        spec = REGISTRY[name]
        present = "✓" if spec.exists() else " "
        print(f"  [{present}] {name:<{name_w}}  {spec.description}", file=stream)


def refresh_one(name: str, *, force: bool = False) -> None:
    if name not in REGISTRY:
        raise KeyError(f"Unknown source {name!r}. Try `list_specs()`.")
    print(f"refresh: {name}")
    REGISTRY[name].refresh(force=force)


def refresh_all(*, force: bool = False) -> None:
    for name in sorted(REGISTRY):
        try:
            refresh_one(name, force=force)
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED: {name}: {e}", file=sys.stderr)


def _main() -> int:
    p = argparse.ArgumentParser(prog="popfc.data.download",
                                description=__doc__.splitlines()[0])
    p.add_argument("--list", action="store_true",
                   help="list registered sources and exit")
    p.add_argument("--source", action="append", default=[],
                   help="refresh a specific source by name (repeatable)")
    p.add_argument("--force", action="store_true",
                   help="re-fetch even if the target already exists")
    args = p.parse_args()

    if args.list:
        list_specs()
        return 0
    if args.source:
        for name in args.source:
            refresh_one(name, force=args.force)
        return 0
    refresh_all(force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
