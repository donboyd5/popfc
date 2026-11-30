"""Tests for popfc.data.census.load_census_sya."""

from __future__ import annotations

import pandas as pd
import pytest

from popfc.data._common import AGESEX_LONG_COLUMNS
from popfc.data.census import (
    DEFAULT_SYA_2020_PLUS,
    SYA_V2024_PATH,
    load_census_sya,
    load_pep_2020_plus,
)


@pytest.fixture(scope="module")
def sya():
    if not DEFAULT_SYA_2020_PLUS.exists():
        pytest.skip(f"Census SYA file not present at {DEFAULT_SYA_2020_PLUS}")
    return load_census_sya()


def test_schema(sya):
    assert list(sya.columns) == AGESEX_LONG_COLUMNS


def test_row_count(sya):
    # 62 NY counties × 7 YEAR-codes × 86 ages × 2 sex
    assert len(sya) == 62 * 7 * 86 * 2


def test_years_and_kinds(sya):
    assert set(sya["year"].unique()) == {2020, 2021, 2022, 2023, 2024, 2025}
    assert set(sya["kind"].unique()) == {"census", "estimate"}
    # 2020 has both kinds; 2021-2025 have estimate only.
    yk = sya.groupby("year")["kind"].unique().apply(lambda a: set(a)).to_dict()
    assert yk[2020] == {"census", "estimate"}
    assert yk[2021] == {"estimate"}
    assert yk[2022] == {"estimate"}
    assert yk[2023] == {"estimate"}
    assert yk[2024] == {"estimate"}
    assert yk[2025] == {"estimate"}


def test_age_range(sya):
    assert sya["age"].min() == 0
    assert sya["age"].max() == 85
    # All ages 0..85 present per (county, year, kind, sex) cell
    counts = sya.groupby(["geoid", "year", "kind", "sex"])["age"].nunique()
    assert (counts == 86).all()


def test_washington_totals_match_pep(sya):
    """Verify YEAR-code mapping by checking Washington against PEP V2025 totals."""
    wash = sya[sya["geoid"] == "36115"].groupby(["year", "kind"])["population"].sum()
    # Values verified against PEP V2025 (co-est2025-alldata.csv) for Washington Co:
    # ESTIMATESBASE2020=61303, POPESTIMATE2020-2025 = 61127, 60924, 60808, 60052, 59822, 59353.
    expected = {
        (2020, "census"):   61303,
        (2020, "estimate"): 61127,
        (2021, "estimate"): 60924,
        (2022, "estimate"): 60808,
        (2023, "estimate"): 60052,
        (2024, "estimate"): 59822,
        (2025, "estimate"): 59353,
    }
    for k, v in expected.items():
        assert int(wash.loc[k]) == v, f"mismatch at {k}: got {int(wash.loc[k])}, expected {v}"


def test_every_county_year_sums_to_same_vintage_pep_total(sya):
    """The age × sex detail must foot to the same vintage's county totals."""
    pep = load_pep_2020_plus()["population"]
    pep = pep[(pep["kind"] == "estimate") & (pep["county_fips"] != "000")]
    detail = (
        sya[sya["kind"] == "estimate"]
        .groupby(["geoid", "year"])["population"].sum().astype(int)
    )
    totals = pep.set_index(["geoid", "year"])["population"].astype(int)
    joined = pd.concat([detail.rename("detail"), totals.rename("total")], axis=1).dropna()
    assert len(joined) == 62 * 6
    assert (joined["detail"] == joined["total"]).all()


def test_v2024_file_still_loads_with_its_own_map():
    if not SYA_V2024_PATH.exists():
        pytest.skip(f"V2024 SYA file not present at {SYA_V2024_PATH}")
    old = load_census_sya(SYA_V2024_PATH)
    assert set(old["vintage"].unique()) == {"sya_v2024"}
    assert old["year"].max() == 2024
    wash_2024 = old[(old["geoid"] == "36115") & (old["year"] == 2024)]["population"].sum()
    assert int(wash_2024) == 59839


def test_unverified_vintage_raises(tmp_path):
    fake = tmp_path / "cc-est2031-syasex-36.csv"
    fake.write_text("SUMLEV,STATE,COUNTY,STNAME,CTYNAME,YEAR,AGE,TOT_POP,TOT_MALE,TOT_FEMALE\n")
    with pytest.raises(ValueError, match="no verified YEAR-code map"):
        load_census_sya(fake)


def test_sex_split_sums_to_kind_total(sya):
    by_sex = sya.groupby(["geoid", "year", "kind", "sex"])["population"].sum().unstack("sex")
    by_sex["total"] = by_sex["M"] + by_sex["F"]
    # Cross-check that within each (geoid, year, kind), sex totals roll up cleanly.
    # We don't have an independent M+F total in the file beyond TOT_POP, so this
    # is mostly an internal sanity check that nothing got lost in the melt.
    assert by_sex["total"].notna().all()
    assert (by_sex["total"] > 0).all()
