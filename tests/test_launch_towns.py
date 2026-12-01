"""Tests for popfc.launch_towns — town launch population with provenance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from popfc.launch import STATUS_CONTROLLED, STATUS_ESTIMATED
from popfc.launch_towns import (
    TOWN_LAUNCH_COLUMNS,
    build_town_launch_population,
    check_town_launch_foots,
    town_launch_summary,
)
from popfc.models.hamilton_perry import (
    shrink_structure_toward_parent,
    single_year_to_five_year_bands,
)

BANDS = [(0, 4), (5, 9), (10, 199)]
TOWNS = {"3611500001": "Alpha town", "3611500002": "Beta town"}


def _detail(values: dict[str, list[float]]):
    return pd.DataFrame([
        {"geoid": g, "geography": TOWNS[g], "sex": sex, "age_band_start": start,
         "age_band_end": end, "population": v * (1.0 if sex == "F" else 0.5)}
        for g, vals in values.items()
        for sex in ("F", "M")
        for (start, end), v in zip(BANDS, vals)
    ])


def _totals(rows: dict[str, float], year: int = 2025):
    return pd.DataFrame({
        "geoid": list(rows), "year": year, "population": list(rows.values()),
        "source": "census_pep", "vintage": "v2025_subest",
    })


def _parent(values: dict[str, list[float]]):
    return pd.DataFrame([
        {"sex": sex, "age_band_start": start, "population": v}
        for sex, vals in values.items() for (start, _), v in zip(BANDS, vals)
    ])


DETAIL = _detail({"3611500001": [100, 200, 300], "3611500002": [50, 50, 100]})
PROJECTED = _detail({"3611500001": [100, 100, 400], "3611500002": [50, 50, 100]})
TOTALS = _totals({"3611500001": 1000.0, "3611500002": 250.0})
PARENT = _parent({"F": [150, 200, 500], "M": [70, 110, 220]})
KW = dict(detail_source="census_acs5", detail_vintage="acs5_2020_2024",
          parent_label="the county's observed 2025 population")


def _build(**kwargs):
    args = dict(detail_year=2022, launch_year=2025, projected=PROJECTED) | KW | kwargs
    return build_town_launch_population(DETAIL, TOTALS, PARENT, **args)


def test_launch_matches_both_sets_of_published_totals():
    launch = _build()
    assert list(launch.columns) == TOWN_LAUNCH_COLUMNS
    assert len(launch) == 2 * 2 * len(BANDS)
    check_town_launch_foots(launch, PARENT)
    by_town = launch.groupby("geoid")["population"].sum().astype(float)
    assert by_town["3611500001"] == pytest.approx(1000.0)
    assert by_town["3611500002"] == pytest.approx(250.0)
    assert (launch["population"].astype(float) >= 0).all()


def test_raw_population_moves_three_fifths_of_the_way_to_the_projection():
    launch = _build()
    cell = launch[(launch["geoid"] == "3611500001") & (launch["sex"] == "F")].set_index(
        "age_band_start")["raw_population"].astype(float)
    assert cell.loc[5] == pytest.approx(200 + 0.6 * (100 - 200))
    assert cell.loc[10] == pytest.approx(300 + 0.6 * (400 - 300))
    assert set(launch["value_status"]) == {STATUS_ESTIMATED}
    assert set(launch["method"]) == {
        "acs_structure_aged_3yr_fitted_to_town_total_and_county_agesex"}
    assert set(launch["vintage"]) == {"acs5_2020_2024+v2025_subest"}
    assert "moved it 3 of 5 years" in launch["notes"].iloc[0]
    assert "published 2025 total (1,000; census_pep v2025_subest)" in launch["notes"].iloc[0]


def test_age_forward_false_keeps_the_detail_structure():
    launch = _build(age_forward=False, projected=None)
    cell = launch[(launch["geoid"] == "3611500001") & (launch["sex"] == "F")].set_index(
        "age_band_start")["raw_population"].astype(float)
    assert cell.loc[5] == pytest.approx(200.0)
    assert set(launch["value_status"]) == {STATUS_ESTIMATED}
    assert "moved it" not in launch["notes"].iloc[0]
    check_town_launch_foots(launch, PARENT)


def test_detail_at_the_launch_year_is_controlled():
    launch = build_town_launch_population(
        DETAIL, TOTALS, PARENT, detail_year=2025, launch_year=2025, **KW)
    assert set(launch["value_status"]) == {STATUS_CONTROLLED}
    check_town_launch_foots(launch, PARENT)


def test_gap_without_projection_raises():
    with pytest.raises(ValueError, match="pass the town model's next projection"):
        _build(projected=None)


def test_launch_beyond_one_step_raises():
    with pytest.raises(ValueError, match="within one 5-year step"):
        _build(launch_year=2028)


def test_missing_town_total_raises():
    with pytest.raises(ValueError, match="no published 2025 total"):
        build_town_launch_population(
            DETAIL, _totals({"3611500001": 1000.0}), PARENT,
            detail_year=2022, launch_year=2025, projected=PROJECTED, **KW)


def test_town_totals_must_sum_to_the_county():
    with pytest.raises(ValueError, match="published town totals sum to"):
        build_town_launch_population(
            DETAIL, _totals({"3611500001": 1000.0, "3611500002": 300.0}), PARENT,
            detail_year=2022, launch_year=2025, projected=PROJECTED, **KW)


def test_summary_has_one_row_per_town_with_control_factor():
    s = town_launch_summary(_build())
    assert len(s) == 2
    row = s.set_index("geoid").loc["3611500001"]
    assert row["population"] == pytest.approx(1000.0)
    assert row["control_factor"] == pytest.approx(1000.0 / float(row["raw_total"]))


def test_check_town_launch_foots_raises_on_miss():
    launch = _build()
    launch.loc[0, "population"] = float(launch.loc[0, "population"]) + 5.0
    with pytest.raises(AssertionError, match="does not sum"):
        check_town_launch_foots(launch, PARENT)


def test_single_year_to_five_year_bands_sums_ages_and_opens_at_85():
    pop = pd.DataFrame({
        "geoid": "36115", "sex": "F", "age": np.arange(0, 91), "population": 1.0,
    })
    out = single_year_to_five_year_bands(pop).set_index("age_band_start")
    assert len(out) == 18
    assert out.loc[0, "population"] == 5.0
    assert out.loc[80, "age_band_end"] == 84
    assert out.loc[85, "population"] == 6.0
    assert out.loc[85, "age_band_end"] == 199


def test_shrink_structure_keeps_totals_and_blends_shares():
    out = shrink_structure_toward_parent(DETAIL, k=750.0)
    before = DETAIL.groupby("geoid")["population"].sum()
    after = out.groupby("geoid")["population"].sum()
    assert np.allclose(after, before)
    # Alpha totals 900, so w = 900 / (900 + 750).
    alpha = out[out["geoid"] == "3611500001"]
    w = 900.0 / 1650.0
    assert np.allclose(alpha["structure_weight"], w)
    cell = alpha[(alpha["sex"] == "F") & (alpha["age_band_start"] == 0)].iloc[0]
    parent_share = (100.0 + 50.0) / DETAIL["population"].sum()
    assert cell["population"] == pytest.approx(w * 100.0 + (1 - w) * 900.0 * parent_share)
    assert cell["population_unblended"] == 100.0


def test_shrink_structure_extremes():
    assert np.allclose(
        shrink_structure_toward_parent(DETAIL, k=0.0)["population"], DETAIL["population"])
    flat = shrink_structure_toward_parent(DETAIL, k=1e12)
    shares = flat.pivot_table(index=["sex", "age_band_start"], columns="geoid", values="population")
    shares = shares / shares.sum()
    assert np.allclose(shares.iloc[:, 0], shares.iloc[:, 1], atol=1e-6)


def test_large_level_gap_adds_a_caution_to_notes():
    totals = _totals({"3611500001": 600.0, "3611500002": 650.0})
    launch = build_town_launch_population(
        DETAIL, totals, PARENT, detail_year=2022, launch_year=2025, projected=PROJECTED, **KW)
    notes = launch.drop_duplicates("geoid").set_index("geoid")["notes"]
    assert "Caution: the published total is -33% from the pre-fit total" in notes["3611500001"]
    assert "Caution" in notes["3611500002"]


def test_small_level_gap_has_no_caution():
    totals = _totals({"3611500001": 900.0, "3611500002": 350.0})
    launch = build_town_launch_population(
        DETAIL, totals, PARENT, detail_year=2022, launch_year=2025, projected=PROJECTED,
        caution_threshold=0.9, **KW)
    assert not launch["notes"].str.contains("Caution").any()


SPECIAL = pd.DataFrame([
    {"geoid": "3611500001", "sex": "M", "age_band_start": 10, "population": 60.0},
    {"geoid": "3611500001", "sex": "M", "age_band_start": 5, "population": 10.0},
])


def test_special_population_is_held_out_of_the_fit_and_added_back():
    launch = _build(special=SPECIAL)
    check_town_launch_foots(launch, PARENT)
    assert list(launch.columns) == TOWN_LAUNCH_COLUMNS

    cell = launch.set_index(["geoid", "sex", "age_band_start"])
    assert cell.loc[("3611500001", "M", 10), "special_population"] == 60.0
    assert cell["special_population"].sum() == 70.0
    assert (cell["population"] >= cell["special_population"]).all()

    household = cell["population"].astype(float) - cell["special_population"].astype(float)
    assert household.groupby("geoid").sum().loc["3611500001"] == pytest.approx(930.0)
    parent_m = PARENT[PARENT["sex"] == "M"].set_index("age_band_start")["population"]
    assert household.xs("M", level="sex").groupby("age_band_start").sum().loc[10] == pytest.approx(
        parent_m[10] - 60.0)

    summary = town_launch_summary(launch).set_index("geoid")
    alpha = summary.loc["3611500001"]
    assert alpha["special_total"] == 70.0 and alpha["population"] == pytest.approx(1000.0)
    assert alpha["control_factor"] == pytest.approx(930.0 / (alpha["raw_total"] - 70.0))
    assert summary.loc["3611500002", "special_total"] == 0.0

    notes = launch.drop_duplicates("geoid").set_index("geoid")["notes"]
    assert "70 are state prisoners" in notes["3611500001"]
    assert "state prisoners" not in notes["3611500002"]


def test_no_special_population_gives_zero_column():
    launch = _build()
    assert (launch["special_population"] == 0).all()
    assert (town_launch_summary(launch)["special_total"] == 0).all()


def test_special_population_for_unknown_town_or_cell_raises():
    with pytest.raises(ValueError, match="towns not in detail"):
        _build(special=SPECIAL.assign(geoid="3611599999"))
    with pytest.raises(ValueError, match="cells not in detail"):
        _build(special=SPECIAL.assign(age_band_start=40))


def test_special_population_larger_than_a_published_total_raises():
    big = SPECIAL.assign(population=[5000.0, 0.0])
    with pytest.raises(ValueError, match="exceeds a published total"):
        _build(special=big)
