"""NCHS bridged-race population estimates: every county, by sex and single
year of age, July 1 of each year 1990-2020.

These are the national fixed-width files behind CDC WONDER (the project's
earlier single-county WONDER export is `popfc.data.cdc`). They give the
back-test a single-year age history for every county, not Washington alone.

Three series, all from the NCHS file server (fetch them with
`python -m popfc.data.download`; the specs are named `nchs_bridged_*`):

| Years     | Files                         | What they are |
|-----------|-------------------------------|---------------|
| 1990-1999 | `icenA1_1.zip` ... `_4.zip`   | Intercensal: consistent with the 1990 and 2000 censuses |
| 2000-2009 | `icen_2000_09_y0004.zip`, `icen_2000_09_y0509.zip` | Revised intercensal: consistent with the 2000 and 2010 censuses |
| 2010-2020 | `pcen_v2020_y1020_txt.zip`    | Vintage 2020 postcensal: carried forward from the 2010 census, **not** consistent with the 2020 census |

The 2010-2020 series drifts away from the 2020 census (Washington County is
about 500 low by 2019). `popfc.backtest.control_to_bands` fits it to the
Census Bureau's intercensal age groups (`popfc.data.census.load_cc_intercensal_agesex`).

Record layout (after a series prefix of 0, 8, or 4 characters): state FIPS
(2), county FIPS (3), age (2, top code 85), race-sex (1; odd = male, even =
female), Hispanic origin (1), then one 8-character population field per
year. The 2010-2020 file's first population field is the April 1, 2010
base, which the loader skips. We sum over race and Hispanic origin.
"""

from __future__ import annotations

import warnings
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from popfc.data._common import coerce_numeric, enforce_agesex_long_schema
from popfc.paths import CDC_DIR

BRIDGED_DIR: Path = CDC_DIR / "bridged_race"
_NCHS = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS"
_FIELD = 8
TOP_CODE_AGE = 85


@dataclass(frozen=True)
class BridgedFile:
    """One NCHS zip file and how to read it."""

    filename: str
    url: str
    prefix_width: int                 # characters before the state FIPS
    years: tuple[int | None, ...]     # one per population field; None = skip
    kind: str                         # "intercensal" | "estimate"
    vintage: str


BRIDGED_FILES: tuple[BridgedFile, ...] = (
    *(
        BridgedFile(
            f"icenA1_{part}.zip",
            f"{_NCHS}/Datasets/nvss/bridgepop/icenA1_{part}.zip",
            0, tuple(range(1990, 2000)), "intercensal", "icen_1990_1999",
        )
        for part in (1, 2, 3, 4)
    ),
    BridgedFile(
        "icen_2000_09_y0004.zip",
        f"{_NCHS}/Datasets/nvss/bridgepop/2000_09/icen_2000_09_y0004.zip",
        8, tuple(range(2000, 2005)), "intercensal", "icen_2000_2009_revised",
    ),
    BridgedFile(
        "icen_2000_09_y0509.zip",
        f"{_NCHS}/Datasets/nvss/bridgepop/2000_09/icen_2000_09_y0509.zip",
        8, tuple(range(2005, 2010)), "intercensal", "icen_2000_2009_revised",
    ),
    BridgedFile(
        "pcen_v2020_y1020_txt.zip",
        f"{_NCHS}/nvss/bridged_race/pcen_v2020_y1020_txt.zip",
        4, (None, *range(2010, 2021)), "estimate", "pcen_v2020",
    ),
)


def _state_lines(path: Path, spec: BridgedFile, state_fips: str) -> list[str]:
    key = state_fips.encode("ascii")
    lo, hi = spec.prefix_width, spec.prefix_width + 2
    lines: list[str] = []
    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        if len(members) != 1:
            raise ValueError(f"nchs_bridged: expected one file in {path.name}, found {members}")
        with zf.open(members[0]) as f:
            for raw in f:
                if raw[lo:hi] == key:
                    lines.append(raw.decode("ascii").rstrip("\r\n"))
    return lines


def _parse(lines: list[str], spec: BridgedFile) -> pd.DataFrame:
    s = pd.Series(lines, dtype="string")
    p = spec.prefix_width
    width = p + 9 + _FIELD * len(spec.years)
    bad = s.str.len() != width
    if bad.any():
        raise ValueError(
            f"nchs_bridged: {int(bad.sum())} records in {spec.filename} are not "
            f"{width} characters wide; the layout has changed"
        )
    label = f"nchs_bridged/{spec.filename}"
    head = pd.DataFrame({
        "state_fips": s.str[p: p + 2],
        "county_fips": s.str[p + 2: p + 5],
        "age": coerce_numeric(s.str[p + 5: p + 7], f"{label}/age"),
        "race_sex": coerce_numeric(s.str[p + 7: p + 8], f"{label}/race_sex"),
    })
    if head["age"].isna().any() or not head["race_sex"].between(1, 8).all():
        raise ValueError(f"nchs_bridged: unreadable age or race-sex code in {spec.filename}")
    head["sex"] = (head["race_sex"] % 2).map({1: "M", 0: "F"})
    frames = []
    for i, year in enumerate(spec.years):
        if year is None:
            continue
        start = p + 9 + _FIELD * i
        pop = coerce_numeric(s.str[start: start + _FIELD], f"{label}/{year}")
        frames.append(
            head.assign(year=year, population=pop)
            .groupby(["state_fips", "county_fips", "year", "sex", "age"], as_index=False)["population"]
            .sum(min_count=1)
        )
    out = pd.concat(frames, ignore_index=True)
    out["kind"] = spec.kind
    out["vintage"] = spec.vintage
    return out


def load_bridged_race_counties(
    directory: Path | str = BRIDGED_DIR,
    *,
    state_fips: str = "36",
    files: tuple[BridgedFile, ...] = BRIDGED_FILES,
    county_names: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Load July 1 population by county, year, sex, and single year of age.

    Returns `AGESEX_LONG_COLUMNS` for every county of `state_fips` and every
    year the files cover. `county_names` maps geoid to a county name for the
    `geography` column; the NCHS files carry codes only.
    """
    directory = Path(directory)
    frames = []
    for spec in files:
        lines = _state_lines(directory / spec.filename, spec, state_fips)
        if lines:
            frames.append(_parse(lines, spec))
    if not frames:
        raise ValueError(f"nchs_bridged: no records for state {state_fips!r} in {directory}")
    out = pd.concat(frames, ignore_index=True)
    dupes = out.duplicated(["county_fips", "year", "sex", "age"])
    if dupes.any():
        raise ValueError(f"nchs_bridged: {int(dupes.sum())} county-year-sex-age cells appear twice")

    out["geoid"] = out["state_fips"] + out["county_fips"]
    names = dict(county_names or {})
    out["geography"] = out["geoid"].map(names)
    missing = sorted(out.loc[out["geography"].isna(), "geoid"].unique())
    if county_names is not None and missing:
        warnings.warn(f"nchs_bridged: no county name for {missing}", stacklevel=2)
    out["age"] = out["age"].astype("Int64")
    out["year"] = out["year"].astype("Int64")
    out["age_top_coded"] = out["age"] == TOP_CODE_AGE
    out["source"] = "nchs_bridged"
    out["notes"] = ""
    out = enforce_agesex_long_schema(out)
    return out.sort_values(["geoid", "year", "sex", "age"]).reset_index(drop=True)
