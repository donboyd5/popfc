"""Census Bureau national population projections: net international migration.

The 2023 National Population Projections publish projected net international
migration by sex and single year of age (top code 85) for 2023-2100. The
project uses the file two ways: its age and sex pattern spreads a county's
net international migrants across ages, and its yearly total is the
long-run national level the forecast returns to.

File: `np2023_d4_mid.csv` (main series). `RACE_HISP = 0` is all groups;
`SEX` is 0 both, 1 male, 2 female; columns `NIM_0 ... NIM_85`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from popfc.data._common import coerce_numeric, read_csv_strings
from popfc.paths import CENSUS_DIR

DEFAULT_NP2023_NIM: Path = CENSUS_DIR / "projections" / "np2023_d4_mid.csv"
NP2023_NIM_URL = (
    "https://www2.census.gov/programs-surveys/popproj/datasets/2023/"
    "2023-popproj/np2023_d4_mid.csv"
)
TOP_CODE_AGE = 85

NIM_PROJECTION_COLUMNS: list[str] = [
    "year", "sex", "age", "age_top_coded", "net_international_migration",
    "series", "source", "vintage", "notes",
]


def load_national_nim_projection(
    path: Path | str = DEFAULT_NP2023_NIM,
    *,
    series: str = "mid",
    vintage: str = "np2023",
) -> pd.DataFrame:
    """Load projected US net international migration by year, sex, and age.

    Returns `NIM_PROJECTION_COLUMNS`, one row per (year, sex M/F, age 0-85),
    all race and Hispanic-origin groups combined.
    """
    raw = read_csv_strings(path)
    allgroups = raw[raw["RACE_HISP"].str.strip() == "0"]
    age_cols = [f"NIM_{a}" for a in range(TOP_CODE_AGE + 1)]
    missing = [c for c in age_cols if c not in raw.columns]
    if missing or f"NIM_{TOP_CODE_AGE + 1}" in raw.columns:
        raise ValueError(f"census_projections: unexpected age columns in {Path(path).name}")
    frames = []
    for code, sex in (("1", "M"), ("2", "F")):
        d = allgroups[allgroups["SEX"].str.strip() == code]
        long = d.melt(id_vars=["YEAR"], value_vars=age_cols, var_name="_col", value_name="_v")
        frames.append(pd.DataFrame({
            "year": coerce_numeric(long["YEAR"], "census_projections/year").astype(int),
            "sex": sex,
            "age": long["_col"].str.removeprefix("NIM_").astype(int),
            "net_international_migration": coerce_numeric(
                long["_v"], f"census_projections/nim/{sex}", dtype="Float64"),
        }))
    out = pd.concat(frames, ignore_index=True)

    both = allgroups[allgroups["SEX"].str.strip() == "0"]
    published = coerce_numeric(both["TOTAL_NIM"], "census_projections/total", dtype="Float64")
    published.index = coerce_numeric(both["YEAR"], "census_projections/year").astype(int)
    summed = out.groupby("year")["net_international_migration"].sum()
    gap = (summed - published.reindex(summed.index)).abs().max()
    if not gap < 0.5:
        raise ValueError(
            f"census_projections: ages and sexes do not sum to TOTAL_NIM (largest gap {gap})"
        )

    out["age_top_coded"] = out["age"] == TOP_CODE_AGE
    out["series"] = series
    out["source"] = "census_natproj"
    out["vintage"] = vintage
    out["notes"] = ""
    return out[NIM_PROJECTION_COLUMNS].sort_values(["year", "sex", "age"]).reset_index(drop=True)
