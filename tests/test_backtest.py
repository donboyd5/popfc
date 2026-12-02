"""Tests for popfc.backtest, the NCHS bridged-race loader, and the
intercensal age-group loader."""

from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import pytest

from popfc.backtest import (
    Method,
    add_errors,
    band_misallocation,
    build_agesex_history,
    cohort_change_rates,
    control_to_bands,
    fertility_scale,
    prepare_history,
    reference_asfr_array,
    residual_net_migrants,
    run_backtest,
    run_benchmarks,
    summarize_errors,
    survival_arrays,
)
from popfc.data.census import load_cc_intercensal_agesex
from popfc.data.nchs_bridged import BridgedFile, load_bridged_race_counties
from popfc.models.cohort_component import project_one_county
from popfc.models.fertility import REPRO_AGE_MAX, REPRO_AGE_MIN
from popfc.models.migration import build_net_migration_rates
from popfc.special_pop import hold_special_population_outside_range

TOP = 85
G = "36999"


def _survival(geoid: str = "36000") -> pd.DataFrame:
    rows = []
    for sex, shift in (("M", 0.0), ("F", 0.002)):
        for age in range(TOP - 1):
            rows.append({"geoid": geoid, "sex": sex, "band_type": "closed", "age": age,
                         "Sx": 0.999 - 0.0006 * age / 10 - 0.00002 * age ** 1.5 + shift})
        rows.append({"geoid": geoid, "sex": sex, "band_type": "boundary", "age": TOP, "Sx": 0.86 + shift})
        rows.append({"geoid": geoid, "sex": sex, "band_type": "birth", "age": -1, "Sx": 0.995 + shift})
    out = pd.DataFrame(rows)
    out["geography"] = "State"
    return out


def _asfr_ref() -> pd.DataFrame:
    ages = np.arange(REPRO_AGE_MIN, REPRO_AGE_MAX + 1)
    return pd.DataFrame({"age": ages, "asfr_per_1000": 100.0 * np.exp(-((ages - 29) / 7.0) ** 2)})


def _history(years=range(2000, 2012), geoids=(G,), seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for g in geoids:
        for y in years:
            for sex in ("M", "F"):
                pop = rng.uniform(200, 400, TOP + 1).round()
                rows.append(pd.DataFrame({
                    "geoid": g, "geography": f"County {g}", "year": y, "sex": sex,
                    "age": np.arange(TOP + 1), "population": pop,
                }))
    return pd.concat(rows, ignore_index=True)


def test_engine_matches_production_forecast():
    """Same rates, same fertility, same survival: the array engine and
    project_one_county give the same population in every cell."""
    hist = _history()
    surv, ref = _survival(), _asfr_ref()
    arrays = prepare_history(hist)
    launch, window, end = 2008, 5, 2011
    totals, bands = run_backtest(
        arrays, surv, ref, [Method("w5", window)], [launch], end_year=end, band_horizons=(3,),
    )

    win = hist[hist["year"].between(launch - window, launch)]
    net_mig = build_net_migration_rates(win, surv, top_code_age=TOP, state_geoid="36000")
    assert net_mig["n_year_pairs"].eq(window).all()
    s_closed, s_boundary, s_birth = survival_arrays(surv)
    k = fertility_scale(arrays.residents, reference_asfr_array(ref), s_birth,
                        launch_index=arrays.year_index(launch))
    asfr = ref.assign(asfr_per_1000=ref["asfr_per_1000"] * k[0])
    prod = project_one_county(
        hist[hist["year"] == launch], launch, end,
        survival=surv, asfr=asfr, net_mig=net_mig, geoid=G, survival_geoid="36000", top_code_age=TOP,
    )
    prod_tot = prod[prod["year"] > launch].groupby("year")["population"].sum().astype(float)
    mine = totals.set_index("year")["forecast"]
    np.testing.assert_allclose(mine.to_numpy(), prod_tot.to_numpy(), rtol=1e-10)

    p = prod[prod["year"] == end].assign(
        age_band_start=lambda d: np.minimum(d["age"] // 5 * 5, 85))
    prod_bands = p.groupby(["sex", "age_band_start"])["population"].sum().astype(float)
    mine_bands = bands.set_index(["sex", "age_band_start"])["forecast"]
    np.testing.assert_allclose(mine_bands.sort_index().to_numpy(), prod_bands.sort_index().to_numpy(), rtol=1e-10)


def test_fertility_scale_reproduces_launch_year_infants():
    hist = _history()
    arrays = prepare_history(hist)
    surv, ref = _survival(), _asfr_ref()
    totals, _ = run_backtest(arrays, surv, ref, [Method("w3", 3)], [2005], end_year=2006)
    # The first forecast year's infants come from launch-year women, scaled so
    # that launch-year infants would have come from the prior year's women.
    _, _, s_birth = survival_arrays(surv)
    asfr = reference_asfr_array(ref)
    i = arrays.year_index(2005)
    k = fertility_scale(arrays.residents, asfr, s_birth, launch_index=i)
    women_prior = arrays.residents[0, i - 1, 1, REPRO_AGE_MIN: REPRO_AGE_MAX + 1]
    share = np.array([1.05 / 2.05, 1 / 2.05])
    implied = k[0] * (women_prior * asfr).sum() / 1000 * (share @ s_birth)
    assert implied == pytest.approx(arrays.residents[0, i, :, 0].sum())
    assert len(totals) == 1


def test_stationary_population_is_forecast_exactly():
    """If every cohort ratio is the same each year, any window recovers it."""
    surv, ref = _survival(), _asfr_ref()
    s_closed, s_boundary, _ = survival_arrays(surv)
    ratio = s_closed + 0.01
    years = list(range(2000, 2016))
    pop = np.zeros((len(years), 2, TOP + 1))
    pop[0] = 300.0
    for t in range(1, len(years)):
        pop[t, :, 0] = 250.0
        pop[t, :, 1:TOP] = pop[t - 1, :, : TOP - 1] * ratio
        pop[t, :, TOP] = (pop[t - 1, :, TOP - 1] + pop[t - 1, :, TOP]) * (s_boundary[:, ] + 0.01)
    rows = [
        pd.DataFrame({"geoid": G, "geography": "X", "year": y, "sex": sex,
                      "age": np.arange(TOP + 1), "population": pop[ti, si]})
        for ti, y in enumerate(years) for si, sex in enumerate(("M", "F"))
    ]
    arrays = prepare_history(pd.concat(rows, ignore_index=True))
    for pooling in ("mean_of_ratios", "ratio_of_sums"):
        rc, rb = cohort_change_rates(arrays.total, s_closed, s_boundary,
                                     launch_index=10, window=7, pooling=pooling)
        np.testing.assert_allclose(rc[0], ratio, rtol=1e-12)
        np.testing.assert_allclose(rb[0], s_boundary + 0.01, rtol=1e-12)
    _, bands = run_backtest(arrays, surv, ref, [Method("w5", 5), Method("w10", 10)], [2010],
                            band_horizons=(5,))
    older = bands[bands["age_band_start"] >= 5]
    np.testing.assert_allclose(older["forecast"], older["actual"], rtol=1e-10)


def test_residual_net_migrants_counts_people_added_beyond_survival():
    surv = _survival()
    s_closed, s_boundary, _ = survival_arrays(surv)
    pop = np.full((1, 2, 2, TOP + 1), 100.0)
    pop[0, 1, :, 1:TOP] = 100.0 * s_closed
    pop[0, 1, :, TOP] = 200.0 * s_boundary
    pop[0, 1, 0, 30] += 7.0
    net = residual_net_migrants(pop, s_closed, s_boundary)
    assert net.shape == (1, 1, 2)
    assert net[0, 0, 0] == pytest.approx(7.0) and net[0, 0, 1] == pytest.approx(0.0)


def test_empty_cells_fall_back_to_survival():
    surv = _survival()
    s_closed, s_boundary, _ = survival_arrays(surv)
    pop = np.full((1, 4, 2, TOP + 1), 100.0)
    pop[0, :, 0, 40] = 0.0
    for pooling in ("mean_of_ratios", "ratio_of_sums"):
        rc, _ = cohort_change_rates(pop, s_closed, s_boundary, launch_index=3, window=3, pooling=pooling)
        assert rc[0, 0, 40] == pytest.approx(s_closed[0, 40])
        assert np.isfinite(rc).all()


def test_migration_weight_zero_leaves_survival_only():
    arrays = prepare_history(_history())
    surv, ref = _survival(), _asfr_ref()
    s_closed, _, _ = survival_arrays(surv)
    _, bands = run_backtest(arrays, surv, ref, [Method("natural", 5, migration_weight=0.0)], [2008],
                            end_year=2009, band_horizons=(1,))
    i = arrays.year_index(2008)
    expect = (arrays.total[0, i, 0, 4:9] * s_closed[0, 4:9]).sum()
    got = bands[(bands["sex"] == "M") & (bands["age_band_start"] == 5)]["forecast"].iloc[0]
    assert got == pytest.approx(expect)


def test_window_longer_than_history_is_skipped_and_guarded():
    arrays = prepare_history(_history(years=range(2000, 2008)))
    surv, ref = _survival(), _asfr_ref()
    totals, _ = run_backtest(arrays, surv, ref, [Method("w5", 5), Method("w10", 10)], [2006])
    assert set(totals["method"]) == {"w5"}
    s_closed, s_boundary, _ = survival_arrays(surv)
    with pytest.raises(ValueError, match="before the start"):
        cohort_change_rates(arrays.total, s_closed, s_boundary, launch_index=3, window=5)


def test_special_population_is_held_at_launch_level():
    hist = _history(years=range(2000, 2011))
    special = pd.DataFrame(
        [{"geoid": G, "year": y, "sex": "M", "age": 30, "population": 150.0 if y <= 2005 else 20.0}
         for y in range(2000, 2011)]
    )
    arrays = prepare_history(hist, special)
    assert arrays.special[0, arrays.year_index(2005), 0, 30] == 150.0
    surv, ref = _survival(), _asfr_ref()
    set_aside, _ = run_backtest(arrays, surv, ref, [Method("aside", 3)], [2005])
    assert (set_aside["special_at_launch"] == 150.0).all()
    np.testing.assert_allclose(
        set_aside["forecast"] - set_aside["forecast_residents"], 150.0)
    assert set(set_aside["special_actual"].round()) == {20.0}
    plain, _ = run_backtest(arrays, surv, ref, [Method("plain", 3, set_aside_special=False)], [2005])
    assert plain["forecast_residents"].isna().all()
    assert not np.allclose(plain["forecast"], set_aside["forecast"])


def test_forecast_past_the_history_has_no_actual():
    arrays = prepare_history(_history(years=range(2000, 2011)))
    totals, bands = run_backtest(arrays, _survival(), _asfr_ref(), [Method("w5", 5)], [2010],
                                 end_year=2020, band_horizons=(5, 10))
    assert len(totals) == 10 and totals["actual"].isna().all() and totals["forecast"].notna().all()
    assert bands["actual"].isna().all() and set(bands["horizon"]) == {5, 10}


def test_benchmarks_and_scoring():
    arrays = prepare_history(_history(years=range(2000, 2011), geoids=("36001", "36003")))
    bench, bench_bands = run_benchmarks(arrays, [2005], trend_windows=(5,), band_horizons=(5,))
    frozen = bench_bands[bench_bands["geoid"] == "36001"]
    assert frozen["forecast"].sum() == pytest.approx(arrays.total[0, 5].sum())
    assert frozen["actual"].sum() == pytest.approx(arrays.total[0, 10].sum())
    assert len(bench_bands) == 2 * 36
    assert set(bench["method"]) == {"no change", "straight line, last 5 years"}
    actual = arrays.total.sum(axis=(2, 3))
    nc = bench[(bench["method"] == "no change") & (bench["geoid"] == "36001")]
    assert (nc["forecast"] == actual[0, 5]).all()
    line = bench[(bench["method"] != "no change") & (bench["geoid"] == "36003") & (bench["horizon"] == 2)]
    assert line["forecast"].iloc[0] == pytest.approx(actual[1, 5] + 2 * (actual[1, 5] - actual[1, 0]) / 5)

    scored = add_errors(bench)
    assert scored["pct_error"].iloc[0] == pytest.approx(
        100 * (bench["forecast"].iloc[0] / bench["actual"].iloc[0] - 1))
    summary = summarize_errors(scored, by=("method",))
    assert set(summary["counties"]) == {2}
    assert (summary["mean_abs_error"] >= summary["mean_error"].abs() - 1e-12).all()


def test_band_misallocation_is_half_the_absolute_gap():
    bands = pd.DataFrame({
        "geoid": G, "geography": "X", "method": "m", "window": 5, "launch_year": 2000,
        "year": 2005, "horizon": 5, "sex": ["M", "M", "F", "F"], "age_band_start": [0, 5, 0, 5],
        "forecast": [110.0, 90.0, 100.0, 100.0], "actual": [100.0, 100.0, 100.0, 100.0],
    })
    assert band_misallocation(bands)["misallocated_pct"].iloc[0] == pytest.approx(2.5)


def test_control_to_bands_hits_targets_and_handles_empty_groups():
    sya = pd.DataFrame({"geoid": G, "year": 2015, "sex": "M", "age": np.arange(TOP + 1),
                        "population": 10.0})
    sya.loc[sya["age"].between(5, 9), "population"] = 0.0
    bands = pd.DataFrame({"geoid": G, "year": 2015, "sex": "M",
                          "age_band_start": np.arange(0, 90, 5), "population": 60.0})
    out = control_to_bands(sya, bands)
    got = out.assign(b=np.minimum(out["age"] // 5 * 5, 85)).groupby("b")["population"].sum()
    np.testing.assert_allclose(got.astype(float), 60.0)
    assert out.loc[out["age"].between(5, 9), "population"].astype(float).tolist() == [12.0] * 5
    assert (out["raw_population"] == sya["population"]).all()
    with pytest.raises(ValueError, match="no target"):
        control_to_bands(sya, bands[bands["age_band_start"] != 40])


def test_build_agesex_history_labels_each_period():
    def block(years, source, vintage):
        d = _history(years=years)
        return d.assign(source=source, vintage=vintage, notes="", state_fips="36", county_fips="999")
    bridged = block(range(2008, 2013), "nchs_bridged", "pcen")
    sya = block(range(2012, 2014), "census_sya", "sya_v2025")
    ic = bridged[bridged["year"].isin([2010, 2011])].assign(
        age_band_start=lambda d: np.minimum(d["age"] // 5 * 5, 85))
    ic = (ic.groupby(["geoid", "year", "sex", "age_band_start"], as_index=False)["population"].sum()
          .assign(population=lambda d: d["population"] * 1.02, source="census_pep", vintage="int"))
    out = build_agesex_history(bridged, ic, sya)
    status = out.groupby("year")["value_status"].first()
    assert status.to_dict() == {2008: "observed", 2009: "observed", 2010: "controlled",
                                2011: "controlled", 2012: "observed", 2013: "observed"}
    assert out.loc[out["year"] == 2012, "source"].eq("census_sya").all()
    mid = out[out["year"] == 2010]
    assert mid["population"].astype(float).sum() == pytest.approx(mid["raw_population"].sum() * 1.02)
    assert mid["source"].eq("nchs_bridged+census_pep").all()
    assert not out.duplicated(["geoid", "year", "sex", "age"]).any()


def test_hold_special_population_outside_range():
    special = pd.DataFrame({"geoid": G, "year": [2008, 2009], "sex": "M", "age": 30,
                            "population": [100.0, 80.0]})
    out = hold_special_population_outside_range(special, range(2006, 2012))
    assert out.set_index("year")["population"].to_dict() == {
        2006: 100.0, 2007: 100.0, 2008: 100.0, 2009: 80.0, 2010: 80.0, 2011: 80.0}


def _bridged_line(prefix: str, county: str, age: int, race_sex: int, hisp: int, pops: list[int]) -> str:
    return f"{prefix}36{county}{age:2d}{race_sex}{hisp}" + "".join(f"{p:8d}" for p in pops)


def test_load_bridged_race_counties(tmp_path):
    spec_a = BridgedFile("a.zip", "", 0, (1990, 1991), "intercensal", "icen")
    spec_b = BridgedFile("b.zip", "", 4, (None, 2010), "estimate", "pcen")
    lines_a = [
        _bridged_line("", "115", 0, 1, 1, [10, 11]),
        _bridged_line("", "115", 0, 3, 2, [1, 2]),
        _bridged_line("", "115", 85, 2, 1, [7, 8]),
        "01001 011" + f"{5:8d}{6:8d}",
    ]
    lines_b = [_bridged_line("2020", "115", 0, 2, 1, [999, 20])]
    for name, lines in (("a.zip", lines_a), ("b.zip", lines_b)):
        with zipfile.ZipFile(tmp_path / name, "w") as zf:
            zf.writestr(name.replace(".zip", ".txt"), "\r\n".join(lines) + "\r\n")
    out = load_bridged_race_counties(tmp_path, files=(spec_a, spec_b),
                                     county_names={"36115": "Washington County"})
    assert set(out["geoid"]) == {"36115"} and set(out["geography"]) == {"Washington County"}
    cell = out.set_index(["year", "sex", "age"])["population"]
    assert cell[(1990, "M", 0)] == 11 and cell[(1991, "M", 0)] == 13
    assert cell[(1990, "F", 85)] == 7 and cell[(2010, "F", 0)] == 20
    assert 999 not in set(out["population"])
    assert out.loc[out["age"] == 85, "age_top_coded"].all()
    assert set(out["kind"]) == {"intercensal", "estimate"}

    with zipfile.ZipFile(tmp_path / "a.zip", "w") as zf:
        zf.writestr("a.txt", lines_a[0] + "   \r\n")
    with pytest.raises(ValueError, match="layout has changed"):
        load_bridged_race_counties(tmp_path, files=(spec_a,))


def test_load_cc_intercensal_agesex(tmp_path):
    bands = [f"AGE{lo}{lo + 4}" for lo in range(0, 85, 5)] + ["AGE85PLUS"]
    cols = ["SUMLEV", "STATE", "COUNTY", "STNAME", "CTYNAME", "YEAR"]
    cols += [f"{b}_{s}" for b in bands for s in ("TOT", "MALE", "FEM")]
    def row(year_code, base):
        vals = ["050", "36", "115", "New York", "Washington County", str(year_code)]
        for i, _ in enumerate(bands):
            vals += [str(2 * base + 2 * i + 1), str(base + i), str(base + i + 1)]
        return ",".join(vals)
    path = tmp_path / "cc.csv"
    path.write_text("\n".join([",".join(cols), row(1, 100), row(2, 200), row(11, 300), row(12, 400)]) + "\n")
    out = load_cc_intercensal_agesex(path)
    assert set(out["year"]) == {2010, 2019}
    assert set(out.loc[out["year"] == 2010, "kind"]) == {"estimates_base", "intercensal"}
    ic = out[out["kind"] == "intercensal"].set_index(["year", "sex", "age_band_start"])["population"]
    assert ic[(2010, "M", 0)] == 200 and ic[(2010, "F", 85)] == 218 and ic[(2019, "M", 5)] == 301
    assert out["age_band_end"].max() == 999 and len(out) == 3 * 36
