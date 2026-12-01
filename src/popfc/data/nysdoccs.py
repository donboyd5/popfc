"""NYS Department of Corrections and Community Supervision (DOCCS):
people held in state prisons, by facility, sex, and age.

Source: data.ny.gov dataset `55zc-sp6m`, "Incarcerated Individuals Under
Custody: Beginning 2008". One record per person held on **March 31** of
each snapshot year. We download counts by snapshot year, housing
facility, gender, and age (the person-level file has no names, and we
keep no other columns).

Why we need it: the Census Bureau counts prisoners where they are held.
When a prison shrinks or closes, the county's population falls, and a
residual-method migration rate reads that as out-migration. The forecast
therefore treats the state prison population as a *special population*:
migration is measured on everyone else, and the prison population is
held at its launch-year level (`popfc.special_pop`).

Scope: state prisons only. County jails and federal prisons are not in
this dataset.

`FACILITY_COUNTIES` assigns each facility to the county it stands in.
The dataset names housing units ("GREAT MEADOW ICP", "CLINTON ANNEX");
a unit belongs to the facility whose name it starts with. The loader
raises on a name it cannot place, so a new facility never goes missing
silently.
"""

from __future__ import annotations

import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from popfc.data._common import coerce_numeric, read_csv_strings
from popfc.paths import DATA_RAW

NYSDOCCS_DIR: Path = DATA_RAW / "nysdoccs"
UNDER_CUSTODY_PATH: Path = NYSDOCCS_DIR / "under_custody_by_facility_sex_age.csv"
_RESOURCE = "https://data.ny.gov/resource/55zc-sp6m.csv"

UNDER_CUSTODY_COLUMNS: list[str] = [
    "state_fips",
    "county_fips",
    "geoid",          # county the facility stands in
    "geography",      # county name
    "mcd_geoid",      # town the facility stands in, where we have verified it; else <NA>
    "year",           # snapshot year; the count is as of March 31
    "facility",       # facility name (housing units rolled up)
    "housing_unit",   # the dataset's own housing facility name
    "sex",            # "F" | "M"
    "age",            # single year of age on the snapshot date
    "population",
    "source",
    "vintage",
    "notes",
]

# facility name prefix -> (county FIPS, county name). Longest prefix wins.
FACILITY_COUNTIES: dict[str, tuple[str, str]] = {
    "ADIRONDACK": ("031", "Essex County"),
    "ALBION": ("073", "Orleans County"),
    "ALTONA": ("019", "Clinton County"),
    "ARTHUR KILL": ("085", "Richmond County"),
    "ARTHURKILL": ("085", "Richmond County"),
    "ARTHURKL": ("085", "Richmond County"),
    "ATTICA": ("121", "Wyoming County"),
    "AUBURN": ("011", "Cayuga County"),
    "BARE HILL": ("033", "Franklin County"),
    "BAYVIEW": ("061", "New York County"),
    "BEACON": ("027", "Dutchess County"),
    "BEDFORD HILLS": ("119", "Westchester County"),
    "BUFFALO": ("029", "Erie County"),
    "BUTLER": ("117", "Wayne County"),
    "CAMP GABRIELS": ("033", "Franklin County"),
    "CAMP GEORGETOWN": ("053", "Madison County"),
    "CAMP MCGREGOR": ("091", "Saratoga County"),
    "CAMP PHARSALIA": ("017", "Chenango County"),
    "CAPE VINCENT": ("045", "Jefferson County"),
    "CAYUGA": ("011", "Cayuga County"),
    "CHATEAUGAY": ("033", "Franklin County"),
    "CLINTON": ("019", "Clinton County"),
    "COLLINS": ("029", "Erie County"),
    "COXSACKIE": ("039", "Greene County"),
    "DOWNSTATE": ("027", "Dutchess County"),
    "EASTERN": ("111", "Ulster County"),
    "EDGECOMBE": ("061", "New York County"),
    "ELMIRA": ("015", "Chemung County"),
    "FISHKILL": ("027", "Dutchess County"),
    "FIVE POINTS": ("099", "Seneca County"),
    "FRANKLIN": ("033", "Franklin County"),
    "FULTON": ("005", "Bronx County"),
    "GOUVERNEUR": ("089", "St. Lawrence County"),
    "GOWANDA": ("029", "Erie County"),
    "GREAT MEADOW": ("115", "Washington County"),
    "GREEN HAVEN": ("027", "Dutchess County"),
    "GREENE": ("039", "Greene County"),
    "GROVELAND": ("051", "Livingston County"),
    "HALE CREEK": ("035", "Fulton County"),
    "HUDSON": ("021", "Columbia County"),
    "LAKEVIEW": ("013", "Chautauqua County"),
    "LINCOLN": ("061", "New York County"),
    "LIVINGSTON": ("051", "Livingston County"),
    "LYON MOUNTAIN": ("019", "Clinton County"),
    "MARCY": ("065", "Oneida County"),
    "MID-ORANGE": ("071", "Orange County"),
    "MID-STATE": ("065", "Oneida County"),
    "MIDSTATE": ("065", "Oneida County"),
    "MOHAWK": ("065", "Oneida County"),
    "MONTEREY": ("097", "Schuyler County"),
    "MORIAH": ("031", "Essex County"),
    "MOUNT MCGREGOR": ("091", "Saratoga County"),
    "OGDENSBURG": ("089", "St. Lawrence County"),
    "ONEIDA": ("065", "Oneida County"),
    "ORLEANS": ("073", "Orleans County"),
    "OTISVILLE": ("071", "Orange County"),
    "QUEENSBORO": ("081", "Queens County"),
    "RIVERVIEW": ("089", "St. Lawrence County"),
    "ROCHESTER": ("055", "Monroe County"),
    "SHAWANGUNK": ("111", "Ulster County"),
    "SING SING": ("119", "Westchester County"),
    "SOUTHPORT": ("015", "Chemung County"),
    "SUL FALLSBG": ("105", "Sullivan County"),
    "SULLIVAN": ("105", "Sullivan County"),
    "SUMMIT": ("095", "Schoharie County"),
    "TACONIC": ("119", "Westchester County"),
    "ULSTER": ("111", "Ulster County"),
    "UPSTATE": ("033", "Franklin County"),
    "WALLKILL": ("111", "Ulster County"),
    "WALSH MEDICAL": ("065", "Oneida County"),
    "WASHINGTON": ("115", "Washington County"),
    "WATERTOWN": ("045", "Jefferson County"),
    "WENDE": ("029", "Erie County"),
    "WILLARD": ("099", "Seneca County"),
    "WOODBOURNE": ("105", "Sullivan County"),
    "WYOMING": ("121", "Wyoming County"),
}

# Facility -> town (10-character county subdivision geoid), filled only where
# we have checked the town against decennial group-quarters counts.
FACILITY_TOWNS: dict[str, str] = {
    "GREAT MEADOW": "3611526715",  # Fort Ann town, Washington County
    "WASHINGTON": "3611526715",    # Fort Ann town, Washington County
}

_SEX = {"MALE": "M", "FEMALE": "F"}


def download_under_custody(
    path: Path | str = UNDER_CUSTODY_PATH, *, force: bool = False
) -> Path:
    """Fetch counts by snapshot year, housing facility, gender, and age.

    The server does the counting; the raw file has one row per
    combination. An existing file is kept unless `force=True`.
    """
    path = Path(path)
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    query = {
        "$select": "snapshot_year,housing_facility,gender,current_age,count(*) as persons",
        "$group": "snapshot_year,housing_facility,gender,current_age",
        "$order": "snapshot_year,housing_facility,gender,current_age",
        "$limit": "1000000",
    }
    url = _RESOURCE + "?" + urllib.parse.urlencode(query)
    with urllib.request.urlopen(url, timeout=300) as resp:  # noqa: S310 (trusted host)
        path.write_bytes(resp.read())
    return path


def facility_for(housing_unit: str) -> str:
    """Return the `FACILITY_COUNTIES` key a housing-unit name belongs to."""
    name = " ".join(housing_unit.upper().split())
    matches = [k for k in FACILITY_COUNTIES if name == k or name.startswith(k + " ")]
    if not matches:
        raise KeyError(
            f"nysdoccs: no county on file for housing facility {housing_unit!r}; "
            "add it to FACILITY_COUNTIES"
        )
    return max(matches, key=len)


def load_under_custody(
    path: Path | str = UNDER_CUSTODY_PATH,
    vintage: str = "doccs_under_custody",
    state_fips: str = "36",
) -> pd.DataFrame:
    """Load state prison population by county, facility, year, sex, and age.

    Returns `UNDER_CUSTODY_COLUMNS`. Rows with no usable age or gender are
    dropped with a warning that counts the people lost.
    """
    raw = read_csv_strings(path)
    raw["persons"] = coerce_numeric(raw["persons"], "nysdoccs/persons")
    raw["year"] = coerce_numeric(raw["snapshot_year"], "nysdoccs/snapshot_year")
    raw["age"] = coerce_numeric(raw["current_age"], "nysdoccs/current_age")
    raw["sex"] = raw["gender"].str.strip().str.upper().map(_SEX)

    unusable = raw["age"].isna() | raw["sex"].isna() | raw["year"].isna()
    if unusable.any():
        import warnings

        warnings.warn(
            f"nysdoccs: dropped {int(raw.loc[unusable, 'persons'].sum())} people in "
            f"{int(unusable.sum())} rows with no usable year, age, or gender",
            stacklevel=2,
        )
    raw = raw[~unusable].copy()

    units = pd.Series(raw["housing_facility"].unique())
    unit_to_facility = dict(zip(units, units.map(facility_for)))
    raw["housing_unit"] = raw["housing_facility"]
    raw["facility"] = raw["housing_unit"].map(unit_to_facility)
    raw["county_fips"] = raw["facility"].map(lambda f: FACILITY_COUNTIES[f][0])
    raw["geography"] = raw["facility"].map(lambda f: FACILITY_COUNTIES[f][1])
    raw["state_fips"] = state_fips
    raw["geoid"] = state_fips + raw["county_fips"]
    raw["mcd_geoid"] = raw["facility"].map(FACILITY_TOWNS).astype("string")
    raw["population"] = raw["persons"]
    raw["source"] = "nysdoccs"
    raw["vintage"] = vintage
    raw["notes"] = "under custody on March 31 of the snapshot year"
    out = raw[UNDER_CUSTODY_COLUMNS].astype({"year": "Int64", "age": "Int64"})
    return out.sort_values(["geoid", "facility", "housing_unit", "year", "sex", "age"]).reset_index(drop=True)
