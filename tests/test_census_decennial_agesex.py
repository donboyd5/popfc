"""Tests for the decennial town age × sex loader (table P12)."""

from __future__ import annotations

import pandas as pd
import pytest

from popfc.data.census_decennial import (
    AGESEX_COLUMNS,
    _AGESEX_VAR_NUMBERS,
    load_decennial_subcounty_agesex,
)


def _write_raw(tmp_path, year: int, template: str, subdivision: str = "02561"):
    row = {"NAME": "Argyle town, Washington County, New York"}
    row |= {template.format(n=n): str(n) for n in _AGESEX_VAR_NUMBERS}
    row |= {"state": "36", "county": "115", "county subdivision": subdivision}
    pd.DataFrame([row]).to_csv(tmp_path / f"ny_cousub_agesex_{year}.csv", index=False)


def test_loader_sums_p12_bins_to_five_year_bands(tmp_path):
    _write_raw(tmp_path, 2020, "P12_{n:03d}N")
    _write_raw(tmp_path, 2010, "P012{n:03d}")
    out = load_decennial_subcounty_agesex(tmp_path)
    assert list(out.columns) == AGESEX_COLUMNS
    assert len(out) == 2 * 2 * 18
    assert set(out["geoid"]) == {"3611502561"}
    y = out[out["year"] == 2020].set_index(["sex", "age_band_start"])["population"]
    # Each bin's count equals its variable number.
    assert y.loc[("M", 0)] == 3
    assert y.loc[("M", 15)] == 6 + 7            # 15-17 and 18-19
    assert y.loc[("M", 20)] == 8 + 9 + 10       # 20, 21, 22-24
    assert y.loc[("F", 0)] == 27
    assert y.loc[("F", 65)] == 44 + 45          # 65-66 and 67-69
    assert y.loc[("F", 85)] == 49
    assert out.loc[out["age_band_start"] == 85, "age_band_end"].eq(199).all()
    assert y.sum() == sum(_AGESEX_VAR_NUMBERS)
    assert set(out["vintage"]) == {"dec2010", "dec2020"}


def test_loader_raises_without_raw_files(tmp_path):
    with pytest.warns(UserWarning, match="missing raw decennial"):
        with pytest.raises(FileNotFoundError):
            load_decennial_subcounty_agesex(tmp_path)
