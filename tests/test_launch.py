"""Tests for popfc.launch — launch-year population with provenance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from popfc.launch import (
    LAUNCH_POPULATION_COLUMNS,
    STATUS_CONTROLLED,
    STATUS_ESTIMATED,
    STATUS_OBSERVED,
    build_launch_population,
    check_launch_foots,
    component_coverage,
    latest_published_total_year,
    launch_summary,
    make_engine_ager,
)

TOP = 5
GEOID = "36115"


def _detail(year: int, per_cell: float = 100.0, vintage: str = "sya_v2025", geoid: str = GEOID):
    ages = np.arange(0, TOP + 1)
    return pd.concat(
        [
            pd.DataFrame({
                "geoid": geoid,
                "geography": "Washington County",
                "year": year,
                "sex": sex,
                "age": ages,
                "population": per_cell,
                "source": "census_sya",
                "vintage": vintage,
            })
            for sex in ("M", "F")
        ],
        ignore_index=True,
    )


def _totals(rows: dict[int, float], geoid: str = GEOID):
    return pd.DataFrame({
        "geoid": geoid,
        "year": list(rows),
        "population": list(rows.values()),
        "source": "census_pep",
        "vintage": "v2025",
    })


def _halving_ager(geoid, pop, year):
    aged = pop[["sex", "age", "population"]].copy()
    aged["population"] = aged["population"] / 2
    return aged, "test rates"


def test_latest_published_total_year_is_min_of_county_maxima():
    totals = pd.concat([_totals({2024: 1, 2025: 1}), _totals({2024: 1}, geoid="36091")])
    assert latest_published_total_year(totals) == 2024
    assert latest_published_total_year(totals, [GEOID]) == 2025


def test_observed_when_detail_sums_to_total():
    launch = build_launch_population(
        _detail(2025), _totals({2025: 1200.0}), top_code_age=TOP
    )
    assert list(launch.columns) == LAUNCH_POPULATION_COLUMNS
    assert set(launch["value_status"]) == {STATUS_OBSERVED}
    assert set(launch["method"]) == {"published_detail"}
    assert (launch["control_factor"] == 1.0).all()
    assert (launch["population"] == launch["raw_population"]).all()
    assert set(launch["source"]) == {"census_sya"}
    assert set(launch["vintage"]) == {"sya_v2025"}
    assert launch["age_top_coded"].sum() == 2
    check_launch_foots(launch)


def test_controlled_when_detail_misses_total():
    launch = build_launch_population(
        _detail(2025, vintage="sya_v2024"), _totals({2025: 1140.0}), top_code_age=TOP
    )
    assert set(launch["value_status"]) == {STATUS_CONTROLLED}
    assert launch["population"].sum() == pytest.approx(1140.0)
    assert launch["raw_population"].sum() == pytest.approx(1200.0)
    assert launch["control_factor"].iloc[0] == pytest.approx(0.95)
    assert set(launch["source"]) == {"popfc_launch"}
    assert set(launch["vintage"]) == {"sya_v2024+v2025"}
    assert "scaled every cell by 0.950000" in launch["notes"].iloc[0]
    # Uniform scaling preserves the age × sex shape.
    share_raw = launch["raw_population"] / launch["raw_population"].sum()
    share_new = launch["population"] / launch["population"].sum()
    assert np.allclose(share_raw.astype(float), share_new.astype(float))
    check_launch_foots(launch)


def test_estimated_when_detail_lags_total():
    launch = build_launch_population(
        _detail(2024, vintage="sya_v2024"),
        _totals({2024: 1200.0, 2025: 900.0}),
        ager=_halving_ager,
        top_code_age=TOP,
    )
    assert set(launch["year"]) == {2025}
    assert set(launch["value_status"]) == {STATUS_ESTIMATED}
    assert set(launch["method"]) == {"aged_forward_1yr_scaled_to_total"}
    assert set(launch["detail_year"]) == {2024}
    assert launch["raw_population"].sum() == pytest.approx(600.0)
    assert launch["population"].sum() == pytest.approx(900.0)
    assert launch["control_factor"].iloc[0] == pytest.approx(1.5)
    note = launch["notes"].iloc[0]
    assert "aged forward 1 year(s)" in note and "2024→2025: test rates" in note
    check_launch_foots(launch)


def test_two_year_gap_ages_twice():
    launch = build_launch_population(
        _detail(2023, vintage="sya_v2023"),
        _totals({2025: 600.0}),
        ager=_halving_ager,
        top_code_age=TOP,
    )
    assert set(launch["method"]) == {"aged_forward_2yr_scaled_to_total"}
    assert launch["raw_population"].sum() == pytest.approx(300.0)
    assert launch["population"].sum() == pytest.approx(600.0)


def test_gap_without_ager_raises():
    with pytest.raises(ValueError, match="pass an ager"):
        build_launch_population(
            _detail(2024), _totals({2025: 900.0}), top_code_age=TOP
        )


def test_missing_total_raises():
    with pytest.raises(ValueError, match="expected one published total"):
        build_launch_population(
            _detail(2025), _totals({2024: 900.0}), launch_year=2025, top_code_age=TOP
        )


def test_mixed_vintages_in_one_year_raise():
    mixed = pd.concat([_detail(2025), _detail(2025, vintage="sya_v2024")])
    with pytest.raises(ValueError, match="more than one detail row"):
        build_launch_population(mixed, _totals({2025: 1200.0}), top_code_age=TOP)


def test_launch_summary_one_row_per_county():
    detail = pd.concat([_detail(2025), _detail(2025, per_cell=50.0, geoid="36091")])
    totals = pd.concat([_totals({2025: 1200.0}), _totals({2025: 630.0}, geoid="36091")])
    summary = launch_summary(build_launch_population(detail, totals, top_code_age=TOP))
    assert list(summary["geoid"]) == ["36091", GEOID]
    by = summary.set_index("geoid")
    assert by.loc[GEOID, "value_status"] == STATUS_OBSERVED
    assert by.loc["36091", "value_status"] == STATUS_CONTROLLED
    assert by.loc["36091", "raw_total"] == pytest.approx(600.0)
    assert by.loc["36091", "population"] == pytest.approx(630.0)


def test_check_launch_foots_raises_on_miss():
    launch = build_launch_population(_detail(2025), _totals({2025: 1200.0}), top_code_age=TOP)
    launch.loc[0, "population"] = launch.loc[0, "population"] + 5
    with pytest.raises(AssertionError, match="does not foot"):
        check_launch_foots(launch)


def test_engine_ager_advances_one_year_with_engine_rates():
    closed_ages = np.arange(0, TOP - 1)
    survival = pd.concat([
        pd.concat([
            pd.DataFrame({"geoid": "36000", "sex": sex, "band_type": "closed",
                          "age": closed_ages, "Sx": 0.99}),
            pd.DataFrame({"geoid": "36000", "sex": sex, "band_type": "boundary",
                          "age": [TOP], "Sx": 0.90}),
            pd.DataFrame({"geoid": "36000", "sex": sex, "band_type": "birth",
                          "age": [0], "Sx": 0.995}),
        ])
        for sex in ("M", "F")
    ], ignore_index=True)
    asfr = pd.DataFrame({
        "geoid": GEOID, "year": [2023] * 40 + [2024] * 40,
        "age": list(range(10, 50)) * 2, "asfr_per_1000": [0.0] * 40 + [50.0] * 40,
    })
    net_mig = pd.concat([
        pd.DataFrame({
            "geoid": GEOID, "geography": "Washington County",
            "year_basis": "avg of 1 pairs: 2023-2024", "sex": sex,
            "band_type": "closed", "age": closed_ages + 1, "source_age": closed_ages,
            "m_rate": 0.01, "n_year_pairs": 1, "notes": "",
        })
        for sex in ("M", "F")
    ], ignore_index=True)

    ager = make_engine_ager(survival, asfr, net_mig, top_code_age=TOP)
    aged, rates = ager(GEOID, _detail(2024)[["sex", "age", "population"]], 2024)

    assert set(aged.columns) == {"sex", "age", "population"}
    assert len(aged) == 2 * (TOP + 1)
    assert rates == "survival geoid 36000; ASFR 2024; net migration avg of 1 pairs: 2023-2024"
    female = aged[aged["sex"] == "F"].set_index("age")["population"].astype(float)
    # Closed cohorts: 100 × (0.99 survival + 0.01 net migration).
    assert np.allclose(female.loc[1:TOP - 1], 100.0)
    # Open band: (100 + 100) × 0.90, no boundary migration row.
    assert female.loc[TOP] == pytest.approx(180.0)


def test_component_coverage_flags_missing_launch_year():
    components = pd.DataFrame({
        "geoid": GEOID,
        "geography": "Washington County",
        "year": [2019, 2024, 2025, 2024, 2025, 2021],
        "measure": ["births", "births", "births", "deaths", "deaths", "deaths"],
        "value": [536.0, 545.0, 540.0, 784.0, 773.0, 800.0],
        "source": ["census_pep"] * 5 + ["nysdoh_vital"],
        "vintage": ["v2020"] + ["v2025"] * 4 + ["d20240307"],
        "notes": "",
    })
    cov = component_coverage(components, 2025, measures=("births", "deaths"))
    # One row per (measure, source): an older vintage does not get its own row.
    assert len(cov) == 3
    pep = cov[cov["source"] == "census_pep"].set_index("measure")
    assert pep["covers_launch_year"].all()
    assert set(pep["vintage"]) == {"v2025"}
    assert pep.loc["births", "launch_value"] == 540.0
    doh = cov[cov["source"] == "nysdoh_vital"].iloc[0]
    assert not doh["covers_launch_year"]
    assert doh["latest_year"] == 2021
    assert pd.isna(doh["launch_value"])
