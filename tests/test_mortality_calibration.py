"""Tests for the deaths calibration in popfc.models.mortality, the per-county
schedules in popfc.models.migration, and popfc.data.census.full_year_components."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from popfc.data.census import full_year_components
from popfc.models.cohort_component import project_one_county
from popfc.models.fertility import REPRO_AGE_MAX, REPRO_AGE_MIN
from popfc.models.migration import build_windowed_migration_rates, residual_migration_by_year
from popfc.models.mortality import (
    MORTALITY_CALIBRATION_COLUMNS,
    SURVIVAL_RATES_COLUMNS,
    calibrate_survival_to_deaths,
    expected_deaths,
    survival_arrays_by_geoid,
)

TOP = 85
STATE = "36000"
COUNTIES = {"36001": 1.25, "36003": 0.70, "36005": 1.00}   # geoid -> true mortality scale
SHARE_M = 1.05 / 2.05


def _survival() -> pd.DataFrame:
    rows = []
    for sex, shift in (("M", 0.0), ("F", 0.002)):
        for age in range(TOP - 1):
            rows.append({"sex": sex, "band_type": "closed", "age": age,
                         "Sx": 0.9985 - 0.00006 * age - 0.00002 * age ** 1.6 + shift})
        rows.append({"sex": sex, "band_type": "boundary", "age": TOP, "Sx": 0.85 + shift})
        rows.append({"sex": sex, "band_type": "birth", "age": -1, "Sx": 0.995 + shift})
    out = pd.DataFrame(rows)
    return out.assign(geoid=STATE, geography="State", year_start=2022, year_end=2022,
                      source="test_lt", vintage="lt2022", notes="")[SURVIVAL_RATES_COLUMNS]


def _population(years=range(2019, 2026)) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    frames = []
    for g in COUNTIES:
        for y in years:
            for sex in ("M", "F"):
                frames.append(pd.DataFrame({
                    "geoid": g, "geography": f"County {g}", "year": y, "sex": sex,
                    "age": np.arange(TOP + 1), "population": rng.uniform(300, 900, TOP + 1).round(),
                }))
    return pd.concat(frames, ignore_index=True)


def _births(years=range(2020, 2026)) -> pd.DataFrame:
    return pd.DataFrame([{"geoid": g, "year": y, "value": 700.0 + 10 * i}
                         for i, g in enumerate(COUNTIES) for y in years])


def _true_deaths(pop: pd.DataFrame, births: pd.DataFrame, years) -> pd.DataFrame:
    """Deaths when each county's survival is the state schedule ** its true scale."""
    s = _survival()
    rows = []
    for g, k in COUNTIES.items():
        for y in years:
            d = 0.0
            for sex, share in (("M", SHARE_M), ("F", 1 - SHARE_M)):
                ss = s[s["sex"] == sex]
                closed = ss[ss["band_type"] == "closed"].sort_values("age")["Sx"].to_numpy() ** k
                boundary = float(ss.loc[ss["band_type"] == "boundary", "Sx"].iloc[0]) ** k
                birth = float(ss.loc[ss["band_type"] == "birth", "Sx"].iloc[0]) ** k
                p = (pop[(pop["geoid"] == g) & (pop["year"] == y - 1) & (pop["sex"] == sex)]
                     .sort_values("age")["population"].to_numpy())
                b = float(births.loc[(births["geoid"] == g) & (births["year"] == y), "value"].iloc[0])
                d += (p[: TOP - 1] * (1 - closed)).sum() + (p[TOP - 1] + p[TOP]) * (1 - boundary)
                d += b * share * (1 - birth)
            rows.append({"geoid": g, "year": y, "value": d, "vintage": "vtest"})
    return pd.DataFrame(rows)


def test_calibration_recovers_the_scale_behind_the_deaths():
    pop, births = _population(), _births()
    years = [2023, 2024, 2025]
    deaths = _true_deaths(pop, births, years)
    survival, cal = calibrate_survival_to_deaths(pop, deaths, births, _survival(), years=years,
                                                 reference_geoid=STATE, top_code_age=TOP)
    assert list(cal.columns) == MORTALITY_CALIBRATION_COLUMNS
    assert list(survival.columns) == SURVIVAL_RATES_COLUMNS
    got = cal.set_index("geoid")["mortality_scale"]
    for g, k in COUNTIES.items():
        assert got[g] == pytest.approx(k, abs=1e-9)
    assert (cal["calibration_years"] == "2023-2025").all() and (cal["n_years"] == 3).all()
    assert (cal["vintage"] == "vtest").all()
    # The county with scale 1 gets the reference schedule back.
    same = survival[survival["geoid"] == "36005"].sort_values(["sex", "age"])["Sx"].astype(float).to_numpy()
    ref = _survival().sort_values(["sex", "age"])["Sx"].to_numpy()
    np.testing.assert_allclose(same, ref, rtol=1e-9)
    assert survival["vintage"].str.endswith("_deaths_2023-2025").all()
    assert survival.groupby("geoid").size().eq(2 * (TOP + 1)).all()


def test_calibrated_schedule_reproduces_published_deaths():
    pop, births = _population(), _births()
    years = [2021, 2022, 2023, 2024, 2025]
    rng = np.random.default_rng(8)
    deaths = _true_deaths(pop, births, years)
    deaths["value"] = (deaths["value"] * rng.uniform(0.9, 1.1, len(deaths))).round()
    survival, cal = calibrate_survival_to_deaths(pop, deaths, births, _survival(), years=years,
                                                 reference_geoid=STATE, top_code_age=TOP)
    implied = expected_deaths(pop, births, survival, years=years, top_code_age=TOP)
    total = implied.groupby("geoid")["expected_deaths"].sum()
    published = deaths.groupby("geoid")["value"].sum()
    np.testing.assert_allclose(total.to_numpy(), published.reindex(total.index).to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(cal.set_index("geoid")["published_deaths"], published.reindex(cal["geoid"]))
    # reference_deaths is what the unscaled schedule implies.
    ref = expected_deaths(pop, births, _survival(), years=years, top_code_age=TOP, reference_geoid=STATE)
    np.testing.assert_allclose(cal.set_index("geoid")["reference_deaths"],
                               ref.groupby("geoid")["expected_deaths"].sum().reindex(cal["geoid"]))
    # More deaths than the reference implies means a scale above 1, and the reverse.
    c = cal.set_index("geoid")
    assert ((c["mortality_scale"] > 1) == (c["published_deaths"] > c["reference_deaths"])).all()


def test_calibration_notes_skipped_years_and_refuses_missing_data():
    pop, births = _population(), _births()
    years = [2021, 2023, 2025]
    deaths = _true_deaths(pop, births, years)
    _, cal = calibrate_survival_to_deaths(pop, deaths, births, _survival(), years=years, top_code_age=TOP)
    assert (cal["notes"] == "years used: 2021,2023,2025").all()
    with pytest.raises(ValueError, match="deaths missing"):
        calibrate_survival_to_deaths(pop, deaths, births, _survival(), years=[2023, 2024], top_code_age=TOP)
    with pytest.raises(ValueError, match="population missing"):
        calibrate_survival_to_deaths(pop[pop["year"] != 2022], deaths, births, _survival(),
                                     years=[2023], top_code_age=TOP)
    with pytest.raises(ValueError, match="births missing"):
        calibrate_survival_to_deaths(pop, deaths, births[births["year"] != 2023], _survival(),
                                     years=[2023], top_code_age=TOP)


def test_survival_arrays_by_geoid_shapes_and_errors():
    s = _survival()
    closed, boundary, birth = survival_arrays_by_geoid(s, ["a", "b"], top_code_age=TOP, reference_geoid=STATE)
    assert closed.shape == (2, 2, TOP - 1) and boundary.shape == (2, 2) and birth.shape == (2, 2)
    assert (closed[0] == closed[1]).all()
    with pytest.raises(ValueError, match="not complete"):
        survival_arrays_by_geoid(s, ["36001"], top_code_age=TOP)


def _asfr() -> pd.DataFrame:
    ages = np.arange(REPRO_AGE_MIN, REPRO_AGE_MAX + 1)
    return pd.DataFrame({"age": ages, "asfr_per_1000": 80.0 * np.exp(-((ages - 29) / 7.0) ** 2)})


def test_per_county_schedules_in_the_migration_residual():
    """A closed population (no migration) aged with its own county schedule
    shows zero migration when measured with that schedule, and false
    migration when measured with the state's."""
    pop0, births = _population(years=[2019]), _births()
    deaths = _true_deaths(pop0, births, [2020])
    county_survival, _ = calibrate_survival_to_deaths(pop0, deaths, births, _survival(), years=[2020],
                                                      top_code_age=TOP)
    zero = pd.concat([pd.DataFrame({
        "geoid": g, "geography": f"County {g}", "year_basis": "test", "sex": sex,
        "band_type": ["closed"] * (TOP - 1) + ["boundary"],
        "age": list(range(1, TOP)) + [TOP], "source_age": list(range(TOP - 1)) + [TOP - 1],
        "m_rate": 0.0, "n_year_pairs": 1, "notes": "",
    }) for g in COUNTIES for sex in ("M", "F")], ignore_index=True)
    hist = pd.concat([
        project_one_county(pop0[pop0["geoid"] == g], 2019, 2024, survival=county_survival, asfr=_asfr(),
                           net_mig=zero, geoid=g, geography=f"County {g}", survival_geoid=g,
                           top_code_age=TOP)
        for g in COUNTIES
    ], ignore_index=True)

    own = build_windowed_migration_rates(hist, county_survival, launch_year=2024, window=5,
                                         top_code_age=TOP, state_geoid=None)
    np.testing.assert_allclose(own["m_rate"].astype(float), 0.0, atol=1e-12)
    by_year = residual_migration_by_year(hist, county_survival, launch_year=2024, window=5,
                                         top_code_age=TOP, state_geoid=None)
    np.testing.assert_allclose(by_year["net_migrants"], 0.0, atol=1e-7)

    state = residual_migration_by_year(hist, _survival(), launch_year=2024, window=5,
                                       top_code_age=TOP, state_geoid=STATE)
    net = state.groupby("geoid")["net_migrants"].sum()
    assert net["36001"] < -100          # death rates above the state's read as out-migration
    assert net["36003"] > 100           # and below it as in-migration
    assert abs(net["36005"]) < 1e-6


def test_full_year_components_drops_stub_years_and_prefers_the_later_vintage():
    def vint(vintage, years, value):
        return pd.DataFrame({"geoid": "36001", "geography": "A County", "year": list(years),
                             "measure": "deaths", "value": value, "source": "census_pep",
                             "vintage": vintage})
    comp = pd.concat([
        vint("v2009", range(2000, 2010), 10.0),
        vint("v2020", range(2010, 2021), 20.0),
        vint("v2025", range(2020, 2026), 30.0),
        vint("v2025", range(2020, 2026), 99.0).assign(measure="births"),
    ], ignore_index=True)
    out = full_year_components(comp, "deaths").set_index("year")
    assert 2000 not in out.index and 2010 not in out.index
    assert out.index.min() == 2001 and out.index.max() == 2025 and len(out) == 24
    assert out.loc[2009, "vintage"] == "v2009" and out.loc[2015, "vintage"] == "v2020"
    assert out.loc[2020, "vintage"] == "v2020" and out.loc[2020, "value"] == 20.0
    assert out.loc[2021, "vintage"] == "v2025" and out.loc[2021, "value"] == 30.0
    with pytest.raises(ValueError, match="no rows"):
        full_year_components(comp, "net_mig")
