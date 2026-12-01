"""Tests for popfc.special_pop and the DOCCS facility lookup."""

from __future__ import annotations

import pandas as pd
import pytest

from popfc.data.nysdoccs import FACILITY_COUNTIES, facility_for, load_under_custody
from popfc.special_pop import (
    add_special_population,
    adjust_components_for_special_population,
    special_population_by_age,
    special_population_by_band,
    special_population_totals,
    subtract_special_population,
)


def _pop(values: dict[tuple[str, int], float], year: int = 2024, geoid: str = "36115") -> pd.DataFrame:
    return pd.DataFrame(
        [{"geoid": geoid, "year": year, "sex": s, "age": a, "population": v}
         for (s, a), v in values.items()]
    )


def test_facility_lookup_uses_longest_prefix():
    assert facility_for("GREAT MEADOW ICP") == "GREAT MEADOW"
    assert facility_for("WASHINGTON ANNEX") == "WASHINGTON"
    assert facility_for("GREENE SHU200") == "GREENE"
    assert facility_for("GREEN HAVEN ICP") == "GREEN HAVEN"
    assert facility_for("MID-STATE SOP") == "MID-STATE"
    assert FACILITY_COUNTIES[facility_for("WALSH MEDICAL (MALE)")][0] == "065"


def test_facility_lookup_raises_on_unknown_name():
    with pytest.raises(KeyError, match="no county on file"):
        facility_for("NEW PRISON GENERAL")
    with pytest.raises(KeyError):
        facility_for("GREENEVILLE")


def test_load_under_custody_maps_counties_and_towns(tmp_path):
    raw = tmp_path / "custody.csv"
    raw.write_text(
        "snapshot_year,housing_facility,gender,current_age,persons\n"
        "2024,GREAT MEADOW ICP,MALE,34,10\n"
        "2024,WASHINGTON,MALE,90,2\n"
        "2024,ALBION FEMALE,FEMALE,40,5\n"
    )
    d = load_under_custody(raw)
    assert d["population"].sum() == 17
    wash = d[d["geoid"] == "36115"]
    assert set(wash["facility"]) == {"GREAT MEADOW", "WASHINGTON"}
    assert (wash["mcd_geoid"] == "3611526715").all()
    albion = d[d["facility"] == "ALBION"].iloc[0]
    assert albion["geoid"] == "36073" and albion["sex"] == "F" and pd.isna(albion["mcd_geoid"])
    assert (d["source"] == "nysdoccs").all()

    by_age = special_population_by_age(d)
    assert by_age.loc[by_age["geoid"] == "36115", "age"].max() == 85
    towns = special_population_by_age(d, geo_col="mcd_geoid")
    assert set(towns["geoid"]) == {"3611526715"} and towns["population"].sum() == 12
    bands = special_population_by_band(by_age)
    assert set(bands.loc[bands["geoid"] == "36115", "age_band_start"]) == {30, 85}
    assert special_population_totals(by_age)["population"].sum() == 17


def test_load_under_custody_warns_on_unusable_rows(tmp_path):
    raw = tmp_path / "custody.csv"
    raw.write_text(
        "snapshot_year,housing_facility,gender,current_age,persons\n"
        "2024,ATTICA GENERAL,MALE,34,10\n"
        "2024,ATTICA GENERAL,UNKNOWN,34,3\n"
    )
    with pytest.warns(UserWarning, match="dropped 3 people"):
        d = load_under_custody(raw)
    assert d["population"].sum() == 10


def test_subtract_and_add_round_trip():
    pop = _pop({("M", 30): 100.0, ("M", 31): 80.0, ("F", 30): 90.0})
    special = _pop({("M", 30): 40.0})
    hh = subtract_special_population(pop, special)
    assert hh.set_index(["sex", "age"])["population"].to_dict() == {
        ("M", 30): 60.0, ("M", 31): 80.0, ("F", 30): 90.0}
    back = add_special_population(hh, special.drop(columns="year"))
    assert back["population"].astype(float).tolist() == pop["population"].tolist()


def test_subtract_floors_at_zero_and_keeps_the_sex_total():
    pop = _pop({("M", 30): 10.0, ("M", 31): 100.0, ("M", 32): 100.0})
    special = _pop({("M", 30): 30.0})
    with pytest.warns(UserWarning, match="moved 20 people"):
        hh = subtract_special_population(pop, special)
    v = hh.set_index("age")["population"].astype(float)
    assert v[30] == 0.0
    assert v.sum() == pytest.approx(180.0)
    assert v[31] == pytest.approx(90.0)


def test_subtract_warns_when_special_cell_has_no_population_row():
    pop = _pop({("M", 30): 100.0})
    special = _pop({("M", 30): 10.0, ("M", 50): 4.0})
    with pytest.warns(UserWarning, match=r"1 special-population cells \(4 people\)"):
        subtract_special_population(pop, special)


def test_subtract_raises_when_special_exceeds_population():
    with pytest.raises(ValueError, match="exceeds the total population"):
        subtract_special_population(_pop({("M", 30): 10.0}), _pop({("M", 30): 30.0}))


def test_add_special_population_applies_to_every_year_and_scenario():
    fc = pd.concat([
        _pop({("M", 30): 50.0, ("F", 30): 60.0}, year=y).assign(scenario=s)
        for y in (2025, 2030) for s in ("baseline", "low")
    ])
    out = add_special_population(fc, pd.DataFrame(
        [{"geoid": "36115", "sex": "M", "age": 30, "population": 7.0}]))
    assert (out.loc[out["sex"] == "M", "population"] == 57.0).all()
    assert (out.loc[out["sex"] == "F", "population"] == 60.0).all()


def test_adjust_components_removes_the_special_population_change():
    comps = pd.DataFrame([
        {"geoid": "36115", "year": y, "measure": m, "value": v, "notes": ""}
        for y, row in {
            2023: {"net_mig": -532.0, "domestic_mig": -630.0, "international_mig": 98.0, "births": 545.0},
            2024: {"net_mig": 14.0, "domestic_mig": -148.0, "international_mig": 162.0, "births": 545.0},
        }.items() for m, v in row.items()
    ] + [{"geoid": "36091", "year": 2024, "measure": "net_mig", "value": 800.0, "notes": ""}])
    totals = pd.DataFrame({"geoid": "36115", "year": [2022, 2023, 2024], "population": [1700.0, 1500.0, 1000.0]})
    out = adjust_components_for_special_population(comps, totals).set_index(["geoid", "year", "measure"])
    assert out.loc[("36115", 2023, "net_mig"), "value"] == -332.0
    assert out.loc[("36115", 2023, "domestic_mig"), "value"] == -430.0
    assert out.loc[("36115", 2024, "net_mig"), "value"] == 514.0
    assert out.loc[("36115", 2024, "international_mig"), "value"] == 162.0
    assert out.loc[("36115", 2024, "births"), "value"] == 545.0
    assert out.loc[("36091", 2024, "net_mig"), "value"] == 800.0
    assert "removed special-population change of -500" in out.loc[("36115", 2024, "net_mig"), "notes"]
    assert out.loc[("36091", 2024, "net_mig"), "notes"] == ""

    skipped = adjust_components_for_special_population(comps, totals, skip_years=(2024,))
    skipped = skipped.set_index(["geoid", "year", "measure"])
    assert skipped.loc[("36115", 2024, "net_mig"), "value"] == 14.0
    assert skipped.loc[("36115", 2023, "net_mig"), "value"] == -332.0
