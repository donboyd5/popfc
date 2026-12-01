"""Back-test of the county forecast: launch from a past year, forecast with
only the history before it, and compare with what was later published.

## What is tested

The county method in Notebooks 07-08: net migration by age and sex measured
by the residual method over a window of years, applied as constant rates;
fertility as a national age pattern scaled to the county's level; state
prisoners set aside and held at their launch-year level.

The engine here is the same arithmetic as
`popfc.models.cohort_component.project_one_county`, written on arrays so
that every county, launch year, and window runs in seconds.
`tests/test_backtest.py` checks that the two agree to rounding error.

## Two things to know when reading results

**Survival drops out.** The engine multiplies each cohort by `S + m`, and
`m` is measured as `(observed cohort ratio) − S`. So when one survival
schedule is used for both steps, as here, a cohort's forecast depends only
on its observed ratios. The schedule matters only where a cell has no
history to measure (it is then the fallback).

**Fertility is scaled to children, not to birth records.** Production scales
the national pattern to published births. Birth records do not reach back to
1990 in this project, so the back-test scales it to the observed number of
children under age 1, which the engine creates from births in the same way.

## History

`build_agesex_history` assembles one series of county population by sex and
single year of age for 1990 on. The 2010-2019 years come from a series that
was never revised to agree with the 2020 census, so `control_to_bands` fits
them to the Census Bureau's intercensal 5-year age groups.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from popfc.models.fertility import REPRO_AGE_MAX, REPRO_AGE_MIN, SEX_RATIO_AT_BIRTH
from popfc.special_pop import subtract_special_population

SEXES: tuple[str, str] = ("M", "F")
POOLINGS: tuple[str, str] = ("mean_of_ratios", "ratio_of_sums")

HISTORY_COLUMNS: list[str] = [
    "state_fips", "county_fips", "geoid", "geography", "year", "sex", "age",
    "population", "value_status", "method", "raw_population",
    "source", "vintage", "notes",
]

BACKTEST_TOTAL_COLUMNS: list[str] = [
    "geoid", "geography", "method", "window", "launch_year", "year", "horizon",
    "forecast", "actual", "forecast_residents", "actual_residents",
    "special_at_launch", "special_actual",
]

BACKTEST_BAND_COLUMNS: list[str] = [
    "geoid", "geography", "method", "window", "launch_year", "year", "horizon",
    "sex", "age_band_start", "forecast", "actual",
]


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------

def control_to_bands(
    sya: pd.DataFrame,
    bands: pd.DataFrame,
    *,
    keys: Sequence[str] = ("geoid", "year", "sex"),
) -> pd.DataFrame:
    """Scale single-year ages so each 5-year age group matches `bands`.

    `sya` has `keys` + `age`, `population`; `bands` has `keys` +
    `age_band_start`, `population`. Returns `sya` with `population` fitted
    and the input kept as `raw_population`. A group that is empty in `sya`
    but not in `bands` is spread evenly over its ages. Every `sya` group
    must have a target.
    """
    keys = list(keys)
    top = int(bands["age_band_start"].max())
    d = sya.copy()
    d["age_band_start"] = np.minimum(d["age"].astype(int) // 5 * 5, top)
    d["raw_population"] = d["population"].astype(float)
    target = bands[[*keys, "age_band_start", "population"]].rename(columns={"population": "_target"})
    d = d.merge(target, on=[*keys, "age_band_start"], how="left", validate="many_to_one")
    if d["_target"].isna().any():
        raise ValueError(
            f"control_to_bands: {int(d['_target'].isna().sum())} rows have no target age group"
        )
    grouped = d.groupby([*keys, "age_band_start"])["raw_population"]
    band_sum = grouped.transform("sum")
    n_ages = grouped.transform("size")
    tgt = d["_target"].astype(float)
    fitted = np.where(band_sum > 0, d["raw_population"] * tgt / band_sum.where(band_sum > 0, 1.0), tgt / n_ages)
    d["population"] = pd.array(fitted, dtype="Float64")
    return d.drop(columns=["_target", "age_band_start"])


def build_agesex_history(
    bridged: pd.DataFrame,
    intercensal_bands: pd.DataFrame,
    sya: pd.DataFrame,
) -> pd.DataFrame:
    """One series of county population by sex and single year of age.

    - Years before the first intercensal year: `bridged` as published.
    - Intercensal years (2010-2019): `bridged` fitted to the intercensal
      5-year age groups by sex; labeled `controlled`.
    - From the first year of `sya` on: the Census single-year file.

    All three inputs are July 1 values; pass `sya` filtered to
    `kind == "estimate"` and `intercensal_bands` to `kind == "intercensal"`.
    Returns `HISTORY_COLUMNS`.
    """
    sya_first = int(sya["year"].min())
    ic_years = sorted(int(y) for y in intercensal_bands["year"].unique())
    b = bridged[bridged["year"] < sya_first]
    gap = sorted(set(range(int(b["year"].min()), sya_first)) - set(int(y) for y in b["year"].unique()))
    if gap:
        raise ValueError(f"build_agesex_history: no data for years {gap}")

    early = b[~b["year"].isin(ic_years)].copy()
    early["value_status"] = "observed"
    early["method"] = "published"
    early["raw_population"] = early["population"].astype(float)

    mid = control_to_bands(b[b["year"].isin(ic_years)], intercensal_bands)
    mid["value_status"] = "controlled"
    mid["method"] = "single-year ages fitted to Census intercensal 5-year age groups by sex"
    mid["source"] = mid["source"].astype(str) + "+" + str(intercensal_bands["source"].iloc[0])
    mid["vintage"] = mid["vintage"].astype(str) + "+" + str(intercensal_bands["vintage"].iloc[0])

    late = sya.copy()
    late["value_status"] = "observed"
    late["method"] = "published"
    late["raw_population"] = late["population"].astype(float)

    out = pd.concat([early, mid, late], ignore_index=True)
    names = (
        out.dropna(subset=["geography"]).sort_values("year").groupby("geoid")["geography"].last()
    )
    out["geography"] = out["geoid"].map(names)
    out["population"] = out["population"].astype("Float64")
    out["year"] = out["year"].astype(int)
    out["age"] = out["age"].astype(int)
    out["notes"] = out["notes"].fillna("")
    return out[HISTORY_COLUMNS].sort_values(["geoid", "year", "sex", "age"]).reset_index(drop=True)


@dataclass(frozen=True)
class HistoryArrays:
    """Population as arrays indexed [county, year, sex (M, F), age]."""

    geoids: np.ndarray
    names: np.ndarray
    years: np.ndarray
    total: np.ndarray
    residents: np.ndarray

    @property
    def special(self) -> np.ndarray:
        return self.total - self.residents

    def year_index(self, year: int) -> int:
        i = int(year) - int(self.years[0])
        if not 0 <= i < len(self.years):
            raise ValueError(f"year {year} is outside the history ({self.years[0]}-{self.years[-1]})")
        return i


def _to_array(frame: pd.DataFrame, geoids: np.ndarray, years: np.ndarray, n_ages: int) -> np.ndarray:
    wide = (
        frame.assign(population=frame["population"].astype(float))
        .pivot_table(index=["geoid", "year", "sex"], columns="age", values="population", aggfunc="sum")
        .reindex(columns=range(n_ages))
    )
    full = pd.MultiIndex.from_product([geoids, years, list(SEXES)], names=["geoid", "year", "sex"])
    wide = wide.reindex(full)
    if wide.isna().any().any():
        missing = wide[wide.isna().any(axis=1)].index[:5].tolist()
        raise ValueError(f"history is not complete; first missing (geoid, year, sex): {missing}")
    return wide.to_numpy().reshape(len(geoids), len(years), len(SEXES), n_ages)


def prepare_history(
    history: pd.DataFrame,
    special: pd.DataFrame | None = None,
    *,
    top_code_age: int = 85,
) -> HistoryArrays:
    """Turn a long history (and an optional special population) into arrays.

    `special` (geoid, year, sex, age, population) is subtracted with
    `popfc.special_pop.subtract_special_population`, the function production
    uses. Years must be consecutive and every (county, year, sex, age) present.
    """
    n_ages = top_code_age + 1
    geoids = np.array(sorted(history["geoid"].unique()))
    years = np.arange(int(history["year"].min()), int(history["year"].max()) + 1)
    total = _to_array(history, geoids, years, n_ages)
    if special is None:
        residents = total.copy()
    else:
        s = special[special["year"].isin(years) & special["geoid"].isin(geoids)]
        res = subtract_special_population(
            history[["geoid", "year", "sex", "age", "population"]], s, label="backtest history",
        )
        residents = _to_array(res, geoids, years, n_ages)
    name_map = history.dropna(subset=["geography"]).groupby("geoid")["geography"].last()
    names = np.array([name_map.get(g, g) for g in geoids])
    return HistoryArrays(geoids, names, years, total, residents)


def survival_arrays(
    survival: pd.DataFrame, *, geoid: str = "36000", top_code_age: int = 85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(closed [sex, age 0..ω-2], boundary [sex], birth [sex]) for one schedule."""
    s = survival[survival["geoid"] == geoid]
    closed, boundary, birth = [], [], []
    for sex in SEXES:
        d = s[s["sex"] == sex]
        c = d[d["band_type"] == "closed"].set_index("age")["Sx"].astype(float).reindex(range(top_code_age - 1))
        b = d[d["band_type"] == "boundary"]
        n = d[d["band_type"] == "birth"]
        if c.isna().any() or len(b) != 1 or len(n) != 1 or int(b["age"].iloc[0]) != top_code_age:
            raise ValueError(
                f"survival_arrays: schedule {geoid!r} sex {sex!r} is not complete for top code {top_code_age}"
            )
        closed.append(c.to_numpy())
        boundary.append(float(b["Sx"].iloc[0]))
        birth.append(float(n["Sx"].iloc[0]))
    return np.array(closed), np.array(boundary), np.array(birth)


def reference_asfr_array(asfr_ref: pd.DataFrame) -> np.ndarray:
    """ASFR per 1,000 women for ages REPRO_AGE_MIN..REPRO_AGE_MAX."""
    return (
        asfr_ref.set_index("age")["asfr_per_1000"].astype(float)
        .reindex(range(REPRO_AGE_MIN, REPRO_AGE_MAX + 1)).fillna(0.0).to_numpy()
    )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def cohort_change_rates(
    pop: np.ndarray,
    s_closed: np.ndarray,
    s_boundary: np.ndarray,
    *,
    launch_index: int,
    window: int,
    pooling: str = "mean_of_ratios",
) -> tuple[np.ndarray, np.ndarray]:
    """`S + m` per (county, sex, source age), from the `window` year-pairs
    that end at the launch year.

    `mean_of_ratios` is production's rule: the residual rate `m` of each
    year-pair, averaged; pairs whose starting cell is empty are skipped, and
    a cell with no usable pair gets `m = 0`. `ratio_of_sums` divides the
    cohort's summed end populations by its summed start populations, which
    weights each pair by its size.
    """
    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}")
    if launch_index - window < 0:
        raise ValueError("window reaches before the start of the history")
    n_ages = pop.shape[-1]
    p0 = pop[:, launch_index - window: launch_index]
    p1 = pop[:, launch_index - window + 1: launch_index + 1]
    src, dst = p0[..., : n_ages - 2], p1[..., 1: n_ages - 1]
    bsrc, bdst = p0[..., n_ages - 2] + p0[..., n_ages - 1], p1[..., n_ages - 1]

    def pooled(src, dst, s):
        ok = src > 0
        safe = np.where(ok, src, 1.0)
        if pooling == "mean_of_ratios":
            m = np.where(ok, dst / safe - s, 0.0).sum(axis=1)
            n = ok.sum(axis=1)
            return s + np.where(n > 0, m / np.where(n > 0, n, 1), 0.0)
        den = src.sum(axis=1)
        return np.where(den > 0, dst.sum(axis=1) / np.where(den > 0, den, 1.0), s)

    return pooled(src, dst, s_closed), pooled(bsrc, bdst, s_boundary)


def residual_net_migrants(
    pop: np.ndarray, s_closed: np.ndarray, s_boundary: np.ndarray,
) -> np.ndarray:
    """Net migrants aged 1 and over implied by each year-pair: the end
    population minus the start population survived one year.

    Returns [county, year-pair, sex]; pair `j` runs from year `j` to `j + 1`.
    A county whose death rates are above the schedule's shows the extra
    deaths here as out-migration.
    """
    n_ages = pop.shape[-1]
    p0, p1 = pop[:, :-1], pop[:, 1:]
    closed = p1[..., 1: n_ages - 1] - p0[..., : n_ages - 2] * s_closed
    boundary = p1[..., n_ages - 1] - (p0[..., n_ages - 2] + p0[..., n_ages - 1]) * s_boundary
    return closed.sum(axis=-1) + boundary


def _birth_shares(srb: float) -> np.ndarray:
    return np.array([srb / (1.0 + srb), 1.0 / (1.0 + srb)])


def fertility_scale(
    pop: np.ndarray,
    asfr: np.ndarray,
    s_birth: np.ndarray,
    *,
    launch_index: int,
    years: int = 1,
    srb: float = SEX_RATIO_AT_BIRTH,
) -> np.ndarray:
    """Per-county multiplier on the reference ASFR that reproduces the observed
    children under age 1 in the last `years` years up to the launch year."""
    if launch_index - years < 0:
        raise ValueError("fertility window reaches before the start of the history")
    women = pop[:, launch_index - years: launch_index, 1, REPRO_AGE_MIN: REPRO_AGE_MAX + 1]
    births_ref = (women * asfr).sum(axis=-1).sum(axis=1) / 1000.0
    infants_ref = births_ref * float(_birth_shares(srb) @ s_birth)
    infants = pop[:, launch_index - years + 1: launch_index + 1, :, 0].sum(axis=(1, 2))
    return np.where(infants_ref > 0, infants / np.where(infants_ref > 0, infants_ref, 1.0), 0.0)


def project(
    base: np.ndarray,
    rate_closed: np.ndarray,
    rate_boundary: np.ndarray,
    fert_scale: np.ndarray,
    asfr: np.ndarray,
    s_birth: np.ndarray,
    n_years: int,
    *,
    srb: float = SEX_RATIO_AT_BIRTH,
) -> np.ndarray:
    """Project `base` [county, sex, age] forward; returns [county, 0..n_years, sex, age]."""
    n_ages = base.shape[-1]
    shares = _birth_shares(srb) * s_birth
    out = np.empty((base.shape[0], n_years + 1, 2, n_ages))
    out[:, 0] = base
    for t in range(n_years):
        old = out[:, t]
        new = out[:, t + 1]
        births = fert_scale * (old[:, 1, REPRO_AGE_MIN: REPRO_AGE_MAX + 1] * asfr).sum(axis=-1) / 1000.0
        new[:, :, 0] = births[:, None] * shares[None, :]
        new[:, :, 1: n_ages - 1] = old[:, :, : n_ages - 2] * rate_closed
        new[:, :, n_ages - 1] = (old[:, :, n_ages - 2] + old[:, :, n_ages - 1]) * rate_boundary
    return out


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Method:
    """One way of forecasting, to be scored."""

    label: str
    window: int
    pooling: str = "mean_of_ratios"
    set_aside_special: bool = True
    fertility_years: int = 1
    migration_weight: float = 1.0   # 1 = measured rates; 0 = survival only


def _bands(a: np.ndarray, top_band: int = 85) -> np.ndarray:
    """Sum the age axis (last) to 5-year groups, open at `top_band`."""
    n_ages = a.shape[-1]
    idx = np.minimum(np.arange(n_ages) // 5 * 5, top_band) // 5
    out = np.zeros((*a.shape[:-1], idx.max() + 1))
    np.add.at(out, (..., idx), a)
    return out


def run_backtest(
    arrays: HistoryArrays,
    survival: pd.DataFrame,
    asfr_ref: pd.DataFrame,
    methods: Sequence[Method],
    launch_years: Sequence[int],
    *,
    end_year: int | None = None,
    band_horizons: Sequence[int] = (5, 10, 15, 20, 25),
    survival_geoid: str = "36000",
    srb: float = SEX_RATIO_AT_BIRTH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast from every launch year with every method and line the
    forecasts up with what was published.

    A launch year is skipped for a method whose window reaches before the
    start of the history. `end_year` may run past the history; `actual` is
    then missing. Returns (`BACKTEST_TOTAL_COLUMNS`, `BACKTEST_BAND_COLUMNS`);
    the second holds sex × 5-year age group detail at `band_horizons`.
    """
    top = arrays.total.shape[-1] - 1
    s_closed, s_boundary, s_birth = survival_arrays(survival, geoid=survival_geoid, top_code_age=top)
    asfr = reference_asfr_array(asfr_ref)
    last = int(arrays.years[-1])
    end = last if end_year is None else int(end_year)
    n_geo = len(arrays.geoids)
    actual_total = arrays.total.sum(axis=(2, 3))
    actual_res = arrays.residents.sum(axis=(2, 3))
    actual_bands = _bands(arrays.total)
    band_starts = np.arange(actual_bands.shape[-1]) * 5

    totals, bands = [], []
    for method in methods:
        pop = arrays.residents if method.set_aside_special else arrays.total
        for launch in launch_years:
            i = arrays.year_index(launch)
            if i - max(method.window, method.fertility_years) < 0 or launch >= end:
                continue
            n = end - launch
            rc, rb = cohort_change_rates(
                pop, s_closed, s_boundary, launch_index=i, window=method.window, pooling=method.pooling,
            )
            if method.migration_weight != 1.0:
                rc = s_closed + method.migration_weight * (rc - s_closed)
                rb = s_boundary + method.migration_weight * (rb - s_boundary)
            k = fertility_scale(pop, asfr, s_birth, launch_index=i, years=method.fertility_years, srb=srb)
            path = project(pop[:, i], rc, rb, k, asfr, s_birth, n, srb=srb)
            held = (arrays.total[:, i] - pop[:, i])
            full = path + held[:, None]

            horizons = np.arange(1, n + 1)
            years = launch + horizons
            seen = years <= last
            idx = np.where(seen, years - int(arrays.years[0]), 0)
            act = np.where(seen[None, :], actual_total[:, idx], np.nan)
            act_res = np.where(seen[None, :], actual_res[:, idx], np.nan)
            frame = pd.DataFrame({
                "geoid": np.repeat(arrays.geoids, n),
                "geography": np.repeat(arrays.names, n),
                "method": method.label,
                "window": method.window,
                "launch_year": launch,
                "year": np.tile(years, n_geo),
                "horizon": np.tile(horizons, n_geo),
                "forecast": full[:, 1:].sum(axis=(2, 3)).ravel(),
                "actual": act.ravel(),
                "forecast_residents": (
                    path[:, 1:].sum(axis=(2, 3)).ravel() if method.set_aside_special else np.nan
                ),
                "actual_residents": act_res.ravel(),
                "special_at_launch": np.repeat(arrays.special[:, i].sum(axis=(1, 2)), n),
                "special_actual": (act - act_res).ravel(),
            })
            totals.append(frame)

            for h in band_horizons:
                if h > n:
                    continue
                fb = _bands(full[:, h])
                if launch + h <= last:
                    ab = actual_bands[:, arrays.year_index(launch + h)]
                else:
                    ab = np.full_like(fb, np.nan)
                shape = fb.shape
                bands.append(pd.DataFrame({
                    "geoid": np.repeat(arrays.geoids, shape[1] * shape[2]),
                    "geography": np.repeat(arrays.names, shape[1] * shape[2]),
                    "method": method.label,
                    "window": method.window,
                    "launch_year": launch,
                    "year": launch + h,
                    "horizon": h,
                    "sex": np.tile(np.repeat(np.array(SEXES), shape[2]), shape[0]),
                    "age_band_start": np.tile(band_starts, shape[0] * shape[1]),
                    "forecast": fb.ravel(),
                    "actual": ab.ravel(),
                }))
    t = pd.concat(totals, ignore_index=True)[BACKTEST_TOTAL_COLUMNS] if totals else pd.DataFrame(columns=BACKTEST_TOTAL_COLUMNS)
    b = pd.concat(bands, ignore_index=True)[BACKTEST_BAND_COLUMNS] if bands else pd.DataFrame(columns=BACKTEST_BAND_COLUMNS)
    return t, b


def run_benchmarks(
    arrays: HistoryArrays,
    launch_years: Sequence[int],
    *,
    trend_windows: Sequence[int] = (10,),
    band_horizons: Sequence[int] = (5, 10, 15, 20, 25),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Naive forecasts, for scale: no change from the launch year, and a
    straight line through the last `w` years of the total.

    Returns (`BACKTEST_TOTAL_COLUMNS` with resident columns missing,
    `BACKTEST_BAND_COLUMNS` for "no change" only: the launch-year sex × age
    group counts carried forward unchanged).
    """
    actual = arrays.total.sum(axis=(2, 3))
    last = int(arrays.years[-1])
    n_geo = len(arrays.geoids)
    out, bands = [], []
    actual_bands = _bands(arrays.total)
    shape = actual_bands.shape[2:]
    cells = shape[0] * shape[1]
    for launch in launch_years:
        i = arrays.year_index(launch)
        n = last - launch
        if n < 1:
            continue
        horizons = np.arange(1, n + 1)
        for h in band_horizons:
            if h > n:
                continue
            bands.append(pd.DataFrame({
                "geoid": np.repeat(arrays.geoids, cells),
                "geography": np.repeat(arrays.names, cells),
                "method": "no change",
                "window": 0,
                "launch_year": launch,
                "year": launch + h,
                "horizon": h,
                "sex": np.tile(np.repeat(np.array(SEXES), shape[1]), n_geo),
                "age_band_start": np.tile(np.arange(shape[1]) * 5, n_geo * shape[0]),
                "forecast": actual_bands[:, i].ravel(),
                "actual": actual_bands[:, i + h].ravel(),
            }))
        specs = [("no change", 0, np.zeros(n_geo))]
        specs += [
            (f"straight line, last {w} years", w, (actual[:, i] - actual[:, i - w]) / w)
            for w in trend_windows if i - w >= 0
        ]
        for label, w, slope in specs:
            fc = actual[:, [i]] + slope[:, None] * horizons[None, :]
            out.append(pd.DataFrame({
                "geoid": np.repeat(arrays.geoids, n),
                "geography": np.repeat(arrays.names, n),
                "method": label,
                "window": w,
                "launch_year": launch,
                "year": np.tile(launch + horizons, n_geo),
                "horizon": np.tile(horizons, n_geo),
                "forecast": fc.ravel(),
                "actual": actual[:, i + 1: i + n + 1].ravel(),
                "forecast_residents": np.nan,
                "actual_residents": np.nan,
                "special_at_launch": np.nan,
                "special_actual": np.nan,
            }))
    return (
        pd.concat(out, ignore_index=True)[BACKTEST_TOTAL_COLUMNS],
        pd.concat(bands, ignore_index=True)[BACKTEST_BAND_COLUMNS],
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def add_errors(totals: pd.DataFrame) -> pd.DataFrame:
    """Add `pct_error` (forecast over actual, percent; positive = too high),
    its absolute value, and the same for the resident population."""
    out = totals.copy()
    out["pct_error"] = 100.0 * (out["forecast"] / out["actual"] - 1.0)
    out["abs_pct_error"] = out["pct_error"].abs()
    out["pct_error_residents"] = 100.0 * (out["forecast_residents"] / out["actual_residents"] - 1.0)
    return out


def summarize_errors(
    scored: pd.DataFrame,
    *,
    by: Sequence[str] = ("method", "horizon"),
    column: str = "pct_error",
) -> pd.DataFrame:
    """Error summary per group: number of forecasts, mean error (bias), mean
    and median absolute error, and the 90th percentile of absolute error."""
    d = scored.dropna(subset=[column])
    g = d.assign(_abs=d[column].abs()).groupby(list(by))
    return pd.DataFrame({
        "forecasts": g[column].size(),
        "counties": g["geoid"].nunique(),
        "launches": g["launch_year"].nunique(),
        "mean_error": g[column].mean(),
        "mean_abs_error": g["_abs"].mean(),
        "median_abs_error": g["_abs"].median(),
        "p90_abs_error": g["_abs"].quantile(0.9),
    }).reset_index()


def band_misallocation(bands: pd.DataFrame) -> pd.DataFrame:
    """Percent of the population in the wrong sex × age group, per forecast:
    `100 × sum(|forecast − actual|) / 2 / sum(actual)`."""
    d = bands.dropna(subset=["actual"])
    keys = ["geoid", "geography", "method", "window", "launch_year", "year", "horizon"]
    g = d.assign(_abs=(d["forecast"] - d["actual"]).abs()).groupby(keys)
    out = (100.0 * g["_abs"].sum() / 2.0 / g["actual"].sum()).rename("misallocated_pct")
    return out.reset_index()
