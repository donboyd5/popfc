"""Tests for the international-migration split: the two Census loaders,
popfc.models.international, the windowed migration rates, and the engine's
`international` input."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from popfc.backtest import cohort_change_rates, prepare_history, survival_arrays
from popfc.data.census import load_pep_2000_2009_components
from popfc.data.census_projections import NIM_PROJECTION_COLUMNS, load_national_nim_projection
from popfc.models.cohort_component import project_one_county
from popfc.models.fertility import REPRO_AGE_MAX, REPRO_AGE_MIN
from popfc.models.international import (
    INTERNATIONAL_HISTORY_COLUMNS,
    US_GEOID,
    build_international_history,
    international_age_pattern,
    international_by_age,
    international_from_national,
    international_share,
    national_nim_path,
)
from popfc.models.migration import (
    NET_MIGRATION_RATES_COLUMNS,
    REFERENCE_PERIOD_COLUMNS,
    build_windowed_migration_rates,
    migration_reference_windows,
    residual_migration_by_year,
)

TOP = 85
G = "36999"
STATES = [f"{i:02d}" for i in range(1, 52)]


def _survival(geoid: str = "36000") -> pd.DataFrame:
    rows = []
    for sex, shift in (("M", 0.0), ("F", 0.002)):
        for age in range(TOP - 1):
            rows.append({"geoid": geoid, "sex": sex, "band_type": "closed", "age": age,
                         "Sx": 0.999 - 0.00006 * age - 0.00002 * age ** 1.5 + shift})
        rows.append({"geoid": geoid, "sex": sex, "band_type": "boundary", "age": TOP, "Sx": 0.86 + shift})
        rows.append({"geoid": geoid, "sex": sex, "band_type": "birth", "age": -1, "Sx": 0.995 + shift})
    out = pd.DataFrame(rows)
    out["geography"] = "State"
    return out


def _asfr() -> pd.DataFrame:
    ages = np.arange(REPRO_AGE_MIN, REPRO_AGE_MAX + 1)
    return pd.DataFrame({"age": ages, "asfr_per_1000": 90.0 * np.exp(-((ages - 29) / 7.0) ** 2)})


def _base_pop(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.concat([
        pd.DataFrame({"geoid": G, "geography": "Test County", "sex": sex,
                      "age": np.arange(TOP + 1), "population": rng.uniform(200, 400, TOP + 1).round()})
        for sex in ("M", "F")
    ], ignore_index=True)


def _rates(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for sex in ("M", "F"):
        m = rng.uniform(-0.03, 0.03, TOP - 1)
        rows.append(pd.DataFrame({"geoid": G, "geography": "Test County", "year_basis": "test", "sex": sex,
                                  "band_type": "closed", "age": np.arange(1, TOP),
                                  "source_age": np.arange(TOP - 1), "m_rate": m,
                                  "n_year_pairs": 1, "notes": ""}))
        rows.append(pd.DataFrame({"geoid": [G], "geography": "Test County", "year_basis": "test", "sex": sex,
                                  "band_type": "boundary", "age": TOP, "source_age": TOP - 1,
                                  "m_rate": rng.uniform(-0.02, 0.02), "n_year_pairs": 1, "notes": ""}))
    return pd.concat(rows, ignore_index=True)


def _pattern() -> pd.DataFrame:
    ages = np.arange(TOP + 1)
    w = np.exp(-((ages - 27) / 12.0) ** 2)
    w[-1] = -0.05 * w.sum()
    frames = [pd.DataFrame({"sex": sex, "age": ages, "share": w * k}) for sex, k in (("M", 0.45), ("F", 0.55))]
    out = pd.concat(frames, ignore_index=True)
    out["share"] = out["share"] / out["share"].sum()
    return out.assign(source="test", vintage="test", notes="")


def _components(vintage: str, years: range, county: dict[int, float], state: float = 1000.0) -> pd.DataFrame:
    rows = []
    for y in years:
        for st in STATES:
            rows.append({"state_fips": st, "county_fips": "000", "geoid": st + "000",
                         "geography": f"State {st}", "year": y, "value": state + y})
        rows.append({"state_fips": "36", "county_fips": "999", "geoid": G, "geography": "Test County",
                     "year": y, "value": county[y]})
    out = pd.DataFrame(rows)
    return out.assign(measure="international_mig", source="census_pep", vintage=vintage, notes="")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def test_load_pep_2000_2009_components(tmp_path):
    path = tmp_path / "co-est2009-alldata.csv"
    pd.DataFrame({
        "SUMLEV": ["040", "050", "050"], "STATE": ["36", "36", "37"], "COUNTY": ["000", "115", "001"],
        "STNAME": ["New York", "New York", "Other"], "CTYNAME": ["New York", "Washington County", "Elsewhere"],
        "INTERNATIONALMIG2000": ["30", "3", "1"], "INTERNATIONALMIG2001": ["120", "15", "2"],
        "DOMESTICMIG2001": ["-500", "-40", "7"], "GQESTIMATESBASE2000": ["9", "9", "9"],
    }).to_csv(path, index=False)
    out = load_pep_2000_2009_components(path)
    assert set(out["geoid"]) == {"36000", "36115"}
    assert set(out["vintage"]) == {"v2009"}
    w = out[(out["geoid"] == "36115") & (out["measure"] == "international_mig")].set_index("year")["value"]
    assert w.to_dict() == {2000: 3, 2001: 15}
    assert len(load_pep_2000_2009_components(path, state_filter=None)["geoid"].unique()) == 3


def _nim_csv(tmp_path, *, break_total: bool = False):
    rows = []
    for year in (2026, 2027):
        male = {f"NIM_{a}": 10 + a % 3 for a in range(TOP + 1)}
        female = {f"NIM_{a}": 12 - a % 2 for a in range(TOP + 1)}
        both = {k: male[k] + female[k] for k in male}
        for sex, cells in (("0", both), ("1", male), ("2", female)):
            total = sum(cells.values()) + (5 if break_total and sex == "0" else 0)
            rows.append({"RACE_HISP": "0", "SEX": sex, "YEAR": str(year), "TOTAL_NIM": str(total),
                         **{k: str(v) for k, v in cells.items()}})
        rows.append({"RACE_HISP": "1", "SEX": "1", "YEAR": str(year), "TOTAL_NIM": "1",
                     **{f"NIM_{a}": "99" for a in range(TOP + 1)}})
    path = tmp_path / "np.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_national_nim_projection(tmp_path):
    out = load_national_nim_projection(_nim_csv(tmp_path))
    assert list(out.columns) == NIM_PROJECTION_COLUMNS
    assert len(out) == 2 * 2 * (TOP + 1)
    assert set(out["sex"]) == {"M", "F"}
    assert out["net_international_migration"].max() < 99      # other race groups left out
    assert out.loc[out["age"] == TOP, "age_top_coded"].all()


def test_load_national_nim_projection_checks_the_published_total(tmp_path):
    with pytest.raises(ValueError, match="TOTAL_NIM"):
        load_national_nim_projection(_nim_csv(tmp_path, break_total=True))


# ---------------------------------------------------------------------------
# History, pattern, shares, paths
# ---------------------------------------------------------------------------

def _three_vintages() -> pd.DataFrame:
    return pd.concat([
        _components("v2009", range(2000, 2010), {y: 10.0 for y in range(2000, 2010)} | {2009: 8.0}),
        _components("v2020", range(2010, 2021), {y: 20.0 for y in range(2010, 2021)} | {2010: 1.0}),
        _components("v2025", range(2020, 2026), {y: 50.0 for y in range(2020, 2026)} | {2020: 0.0}),
    ], ignore_index=True)


def test_international_history_takes_each_year_from_the_right_vintage():
    out = build_international_history(_three_vintages())
    assert list(out.columns) == INTERNATIONAL_HISTORY_COLUMNS
    c = out[out["geoid"] == G].set_index("year")
    assert c.index.min() == 2001 and c.index.max() == 2025      # 2000 is a stub with nothing before it
    assert c.loc[2009, "vintage"] == "v2009" and c.loc[2009, "international_mig"] == 8.0
    assert c.loc[2015, "vintage"] == "v2020"
    # 2020: Vintage 2020 covers the full year; Vintage 2025 has only April-June.
    assert c.loc[2020, "vintage"] == "v2020" and c.loc[2020, "international_mig"] == 20.0
    assert c.loc[2021, "vintage"] == "v2025"
    # 2010: no vintage covers the full year.
    assert c.loc[2010, "value_status"] == "estimated"
    assert c.loc[2010, "international_mig"] == pytest.approx(1.0 + 0.75 * 8.0)
    assert (c.drop(index=2010)["value_status"] == "observed").all()

    us = out[out["geoid"] == US_GEOID].set_index("year")["international_mig"]
    assert us.loc[2015] == pytest.approx(len(STATES) * (1000.0 + 2015))
    assert us.loc[2010] == pytest.approx(len(STATES) * ((1000.0 + 2010) + 0.75 * (1000.0 + 2009)))


def test_international_history_needs_every_state():
    comp = _three_vintages()
    with pytest.raises(ValueError, match="every state row"):
        build_international_history(comp[~((comp["geoid"] == "07000") & (comp["vintage"] == "v2020"))])


def test_age_pattern_sums_to_one_and_spreads_totals(tmp_path):
    nim = load_national_nim_projection(_nim_csv(tmp_path))
    pattern = international_age_pattern(nim, years=(2026, 2027))
    assert pattern["share"].sum() == pytest.approx(1.0)
    assert len(pattern) == 2 * (TOP + 1)
    totals = pd.DataFrame({"geoid": [G, G], "year": [2026, 2027], "international_mig": [40.0, -10.0]})
    by_age = international_by_age(totals, pattern)
    assert by_age.groupby("year")["migrants"].sum().to_dict() == pytest.approx({2026: 40.0, 2027: -10.0})
    with pytest.raises(ValueError, match="no projection rows"):
        international_age_pattern(nim, years=(2040, 2041))


def test_international_share_is_a_ratio_of_sums():
    hist = build_international_history(_three_vintages())
    sh = international_share(hist, years=(2021, 2025)).set_index("geoid")
    us = sum(len(STATES) * (1000.0 + y) for y in range(2021, 2026))
    assert sh.loc[G, "share"] == pytest.approx(250.0 / us)
    assert sh.loc[US_GEOID, "share"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="lack some of the years"):
        international_share(hist, years=(1999, 2005))


def test_national_path_holds_then_returns_to_the_long_run():
    long_run = pd.Series({y: 900.0 + (y - 2026) for y in range(2026, 2051)})
    path = national_nim_path(2026, 2050, hold_level=300.0, hold_through=2035, long_run=long_run, return_by=2040)
    assert (path.loc[2026:2035] == 300.0).all()
    assert path.loc[2040] == long_run.loc[2040] and path.loc[2050] == long_run.loc[2050]
    step = (long_run.loc[2040] - 300.0) / 5
    np.testing.assert_allclose(path.loc[2036:2039].to_numpy(), 300.0 + step * np.arange(1, 5))
    held = national_nim_path(2026, 2050, hold_level=300.0, hold_through=2030, long_run=0.0)
    assert (held == 300.0).all()
    with pytest.raises(ValueError, match="return_by"):
        national_nim_path(2026, 2050, hold_level=1.0, hold_through=2035, long_run=2.0, return_by=2035)


def test_international_from_national_multiplies_share_by_level():
    shares = pd.DataFrame({"geoid": [G, "36998"], "geography": ["A", "B"], "share": [0.001, 0.0005]})
    out = international_from_national(shares, pd.Series({2026: 1000.0, 2027: 2000.0}))
    got = out.set_index(["geoid", "year"])["international_mig"].to_dict()
    assert got == pytest.approx({(G, 2026): 1.0, (G, 2027): 2.0, ("36998", 2026): 0.5, ("36998", 2027): 1.0})


# ---------------------------------------------------------------------------
# Engine and rates
# ---------------------------------------------------------------------------

def _simulated_history(years: int = 6) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A history the engine produced from known domestic rates plus known
    international arrivals. Returns (history, true rates, arrivals by age)."""
    rates, pattern = _rates(), _pattern()
    totals = pd.DataFrame({"geoid": G, "year": np.arange(2001, 2001 + years),
                           "international_mig": np.linspace(40.0, 400.0, years)})
    arrivals = international_by_age(totals, pattern)
    hist = project_one_county(
        _base_pop(), 2000, 2000 + years, survival=_survival(), asfr=_asfr(), net_mig=rates,
        geoid=G, geography="Test County", survival_geoid="36000", top_code_age=TOP,
        international=arrivals,
    )
    return hist, rates, arrivals


def test_engine_adds_international_migrants_after_aging():
    rates, pattern = _rates(), _pattern()
    arrivals = international_by_age(
        pd.DataFrame({"geoid": [G], "year": [2001], "international_mig": [120.0]}), pattern)
    kw = dict(survival=_survival(), asfr=_asfr(), net_mig=rates, geoid=G, survival_geoid="36000",
              top_code_age=TOP)
    without = project_one_county(_base_pop(), 2000, 2002, **kw)
    with_i = project_one_county(_base_pop(), 2000, 2002, international=arrivals, **kw)
    diff = (with_i.set_index(["year", "sex", "age"])["population"].astype(float)
            - without.set_index(["year", "sex", "age"])["population"].astype(float))
    want = arrivals.set_index(["year", "sex", "age"])["migrants"]
    np.testing.assert_allclose(diff.loc[2001].sort_index().to_numpy(), want.loc[2001].sort_index().to_numpy(),
                               atol=1e-9)
    assert (diff.loc[2000] == 0).all()
    assert diff.loc[2002].sum() != pytest.approx(0.0)      # the arrivals age and stay; no new ones in 2002
    assert with_i["projection_vintage"].str.endswith("_intl").all()


def test_engine_does_not_let_emigration_empty_a_cell_below_zero():
    pattern = _pattern()
    leaving = international_by_age(
        pd.DataFrame({"geoid": [G], "year": [2001], "international_mig": [-5_000_000.0]}), pattern)
    out = project_one_county(
        _base_pop(), 2000, 2001, survival=_survival(), asfr=_asfr(), net_mig=_rates(), geoid=G,
        survival_geoid="36000", top_code_age=TOP, international=leaving,
    )
    assert (out["population"].astype(float) >= 0).all()


def test_windowed_rates_recover_the_domestic_rates_behind_a_history():
    hist, true_rates, arrivals = _simulated_history()
    got = build_windowed_migration_rates(
        hist, _survival(), launch_year=2006, window=6, international=arrivals, top_code_age=TOP)
    assert list(got.columns) == NET_MIGRATION_RATES_COLUMNS
    assert (got["n_year_pairs"] == 6).all()
    assert got["notes"].str.contains("international migration removed").all()
    keys = ["sex", "band_type", "source_age"]
    m = got.merge(true_rates, on=keys, suffixes=("_got", "_true"))
    assert len(m) == len(true_rates)
    np.testing.assert_allclose(m["m_rate_got"].astype(float), m["m_rate_true"].astype(float), atol=1e-12)

    # Left in, the same history gives rates that are too high.
    total = build_windowed_migration_rates(hist, _survival(), launch_year=2006, window=6, top_code_age=TOP)
    young = total.merge(true_rates, on=keys, suffixes=("_got", "_true"))
    young = young[young["source_age"].between(15, 40) & (young["band_type"] == "closed")]
    assert (young["m_rate_got"].astype(float) > young["m_rate_true"].astype(float)).all()
    assert (total["notes"] == "").all()


def test_windowed_rates_match_the_backtest_pooled_rates():
    hist, _, _ = _simulated_history()
    surv = _survival()
    arrays = prepare_history(hist)
    s_closed, s_boundary, _ = survival_arrays(surv)
    rc, rb = cohort_change_rates(arrays.residents, s_closed, s_boundary,
                                 launch_index=arrays.year_index(2006), window=4, pooling="ratio_of_sums")
    got = build_windowed_migration_rates(hist, surv, launch_year=2006, window=4, top_code_age=TOP)
    for i, sex in enumerate(("M", "F")):
        g = got[got["sex"] == sex]
        closed = g[g["band_type"] == "closed"].sort_values("source_age")["m_rate"].astype(float).to_numpy()
        np.testing.assert_allclose(closed + s_closed[i], rc[0, i], rtol=1e-12)
        boundary = float(g.loc[g["band_type"] == "boundary", "m_rate"].iloc[0])
        assert boundary + s_boundary[i] == pytest.approx(rb[0, i], rel=1e-12)


def test_windowed_rates_need_a_complete_window():
    hist, _, _ = _simulated_history()
    with pytest.raises(ValueError, match="not complete"):
        build_windowed_migration_rates(hist[hist["year"] != 2003], _survival(), launch_year=2006,
                                       window=6, top_code_age=TOP)


def test_residual_by_year_splits_domestic_and_international():
    hist, _, arrivals = _simulated_history()
    by_year = residual_migration_by_year(
        hist, _survival(), launch_year=2006, window=6, international=arrivals, top_code_age=TOP)
    assert by_year["year"].tolist() == list(range(2001, 2007))
    ages_1_up = arrivals[arrivals["age"] >= 1].groupby("year")["migrants"].sum()
    np.testing.assert_allclose(by_year["international_migrants"], ages_1_up.to_numpy())
    np.testing.assert_allclose(by_year["domestic_migrants"] + by_year["international_migrants"],
                               by_year["net_migrants"])
    start = hist[hist["year"] == 2000]["population"].astype(float).sum()
    assert by_year["start_population"].iloc[0] == pytest.approx(start)


def test_reference_windows_pick_the_best_and_worst_stretch():
    migrants = [10, 10, -50, -50, -50, 20, 80, 80, 80, 0]
    by_year = pd.DataFrame({
        "geoid": G, "geography": "Test County", "year": np.arange(2011, 2021),
        "start_population": 1000.0, "net_migrants": migrants,
        "international_migrants": 0.0, "domestic_migrants": np.array(migrants, dtype=float),
    })
    ref = migration_reference_windows(by_year, span=3)
    assert list(ref.columns) == REFERENCE_PERIOD_COLUMNS
    r = ref.set_index("window_kind")
    assert (r.loc["worst", "year_start"], r.loc["worst", "year_end"]) == (2013, 2015)
    assert (r.loc["best", "year_start"], r.loc["best", "year_end"]) == (2017, 2019)
    assert float(r.loc["worst", "avg_rate"]) == pytest.approx(-0.05)
    assert float(r.loc["best", "avg_rate"]) == pytest.approx(0.08)
    assert float(r.loc["baseline", "avg_rate"]) == pytest.approx(sum(migrants) / 10 / 1000.0)
    assert r.loc["baseline", "n_years"] == 10
    with pytest.raises(ValueError, match="consecutive"):
        migration_reference_windows(by_year[by_year["year"] != 2015], span=3)
