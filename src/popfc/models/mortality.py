"""Derive single-year survival rates from period life tables.

Inputs come from `data_interim/life_tables.parquet` (built by Notebook 04),
in the `LIFE_TABLE_COLUMNS` schema. This module emits a parallel schema —
`SURVIVAL_RATES_COLUMNS` — that the Phase-3 cohort-component model consumes
directly.

## Demographic conventions

For a single-year period life table with closed bands at ages 0, 1, 2,
..., ω-1 and an open band at ages ω+ (e.g., ω=100 for NCHS NVSR tables),
we compute three kinds of survival ratios, following Preston / Heuveline
/ Guillot, *Demography* (2001), §6.1:

1. **Closed-band survival** for x = 0, 1, ..., ω-2:

        S(x → x+1) = L(x+1) / L(x)

    The standard "person-years ratio". Gives the per-year survival of a
    person aged x at time t into age x+1 at time t+1.

2. **Open-band combined survival**:

        S(boundary) = L(ω) / [ L(ω-1) + L(ω) ]

    This single rate handles BOTH the inflow from the last closed band
    (ω-1) into the open band AND the retention of those already in the
    open band. Applied to the *sum* of P(ω-1, t) and P(ω, t) to give
    P(ω, t+1). The formula reflects that under stationarity, L(ω)
    person-years above ω are jointly attributable to the cohort flowing
    in from ω-1 and the cohort already at ω+.

    (A naive `L(ω) / L(ω-1)` is **not** a survival probability — it's a
    person-years ratio that can exceed 1, because L(ω) covers many years
    of life while L(ω-1) covers just one. Don't use it directly.)

3. **Birth-to-age-0 survival**:

        S(birth) = L(0) / radix     where radix = l(0), conventionally 100,000

    The fraction of births surviving to age 0 (the next July 1 reference
    date). For 2023 US: L(0) = 99,515 → S = 0.99515.

## Projection identity

Putting the three pieces together, single-year cohort-component projection
of population by single age and sex:

    P(0,    t+1) = B(t)              * S(birth)
    P(x+1,  t+1) = P(x, t)           * S(x → x+1)       for x = 0, ..., ω-2
    P(ω,    t+1) = [P(ω-1, t) + P(ω, t)] * S(boundary)

The cohort-component engine will assemble these into the projection. This
module just produces the survival rates.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from popfc.data._common import LIFE_TABLE_COLUMNS  # re-exported for callers

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

SURVIVAL_RATES_COLUMNS: list[str] = [
    "geoid",
    "geography",
    "year_start",
    "year_end",
    "sex",
    "band_type",     # "birth" | "closed" | "boundary"
    "age",           # int. -1 for "birth" rows; x (the FROM age) for "closed";
                     # ω (the open-band start age) for "boundary"
    "Sx",            # nullable Float64 in (0, 1]
    "source",
    "vintage",
    "notes",
]

# Default radix used by NCHS NVSR life tables (and almost every other).
DEFAULT_RADIX = 100_000


# ---------------------------------------------------------------------------
# Scalar / vector building blocks
# ---------------------------------------------------------------------------

def boundary_survival_factor(L_last_closed: float, L_open: float) -> float:
    """Open-band combined survival rate (Preston §6.1).

    Returns L(ω) / [L(ω-1) + L(ω)], to be applied to the SUM of P(ω-1) and
    P(ω) when projecting forward one year. Always in (0, 1).
    """
    if not (np.isfinite(L_last_closed) and np.isfinite(L_open)):
        raise ValueError("boundary_survival_factor: inputs must be finite")
    denom = L_last_closed + L_open
    if denom <= 0:
        raise ValueError("boundary_survival_factor: L_last_closed + L_open must be positive")
    return float(L_open / denom)


def birth_survival_factor(L0: float, radix: float = DEFAULT_RADIX) -> float:
    """Birth-to-age-0 survival ratio L(0) / radix.

    For NCHS NVSR tables radix = l(0) = 100,000.
    """
    if not np.isfinite(L0) or L0 <= 0:
        raise ValueError(f"birth_survival_factor: L0 must be finite-positive, got {L0!r}")
    if radix <= 0:
        raise ValueError(f"birth_survival_factor: radix must be positive, got {radix!r}")
    return float(L0 / radix)


def closed_band_survival(Lx: Sequence[float]) -> np.ndarray:
    """Closed-band survival ratios from a sorted-by-age sequence of Lx values.

    Given Lx of length N (one value per single-year age band, oldest band
    last), returns an array of length N-1 with S(x → x+1) = L(x+1) / L(x).
    The caller treats the last (open) band separately via
    `boundary_survival_factor`.
    """
    arr = np.asarray(Lx, dtype=float)
    if arr.ndim != 1:
        raise ValueError("closed_band_survival: Lx must be 1-D")
    if (arr <= 0).any():
        raise ValueError("closed_band_survival: all Lx must be positive")
    return arr[1:] / arr[:-1]


# ---------------------------------------------------------------------------
# Frame-level builder
# ---------------------------------------------------------------------------

def _single_table_survival(
    lt_sub: pd.DataFrame,
    *,
    radix: float = DEFAULT_RADIX,
) -> pd.DataFrame:
    """Compute survival rates for one (geoid, year, sex) life-table slice."""
    if lt_sub.empty:
        return pd.DataFrame(columns=SURVIVAL_RATES_COLUMNS)

    lt_sub = lt_sub.sort_values("age").reset_index(drop=True)
    is_open = lt_sub["age_band"].astype(str).str.endswith("+")
    if int(is_open.sum()) != 1:
        raise ValueError(
            "_single_table_survival: expected exactly one open band, got "
            f"{int(is_open.sum())} for slice "
            f"geoid={lt_sub['geoid'].iloc[0]!r} sex={lt_sub['sex'].iloc[0]!r}"
        )
    if not bool(is_open.iloc[-1]):
        raise ValueError("_single_table_survival: open band must be the last row after sorting")

    Lx_all = lt_sub["Lx"].astype(float).to_numpy()
    omega = int(lt_sub["age"].iloc[-1])

    # Closed: x = 0, ..., ω-2. Sx[x] = L(x+1)/L(x). That's the first ω-1
    # entries of `closed_band_survival(Lx_all)`. We deliberately do NOT use
    # the last entry of that array (which would be L(ω)/L(ω-1), a person-
    # years ratio rather than a survival probability — see module docstring).
    closed_pairs = closed_band_survival(Lx_all)[:-1]  # length = ω-1
    closed_ages = lt_sub["age"].iloc[:-2].astype(int).to_numpy()  # 0 .. ω-2
    if len(closed_pairs) != len(closed_ages):
        raise AssertionError(
            f"closed-band length mismatch: {len(closed_pairs)} pairs vs "
            f"{len(closed_ages)} ages"
        )

    # Boundary: combined inflow + retention rate for the open band.
    Sx_boundary = boundary_survival_factor(
        L_last_closed=float(Lx_all[-2]),
        L_open=float(Lx_all[-1]),
    )

    # Birth: L(0) / radix.
    L0 = float(lt_sub.loc[lt_sub["age"] == 0, "Lx"].iloc[0])
    Sx_birth = birth_survival_factor(L0, radix=radix)

    meta = {
        "geoid": lt_sub["geoid"].iloc[0],
        "geography": lt_sub["geography"].iloc[0],
        "year_start": int(lt_sub["year_start"].iloc[0]),
        "year_end": int(lt_sub["year_end"].iloc[0]),
        "sex": lt_sub["sex"].iloc[0],
        "source": lt_sub["source"].iloc[0],
        "vintage": lt_sub["vintage"].iloc[0],
    }

    birth_row = pd.DataFrame([{
        **meta,
        "band_type": "birth",
        "age": -1,
        "Sx": Sx_birth,
        "notes": f"L(0)={L0:.2f}, radix={radix:g}",
    }])
    closed_rows = pd.DataFrame({
        **{k: [v] * len(closed_ages) for k, v in meta.items()},
        "band_type": "closed",
        "age": closed_ages,
        "Sx": closed_pairs,
        "notes": "",
    })
    boundary_row = pd.DataFrame([{
        **meta,
        "band_type": "boundary",
        "age": omega,
        "Sx": Sx_boundary,
        "notes": (
            f"L({omega - 1})={Lx_all[-2]:.2f}, L({omega}+)={Lx_all[-1]:.2f}"
        ),
    }])

    out = pd.concat([birth_row, closed_rows, boundary_row], ignore_index=True)
    out["Sx"] = out["Sx"].astype("Float64")
    out["age"] = out["age"].astype(int)
    for col in SURVIVAL_RATES_COLUMNS:
        if col not in out.columns:
            out[col] = None
    return out[SURVIVAL_RATES_COLUMNS]


def _reband_to_top_code(
    lt_sub: pd.DataFrame,
    top_code_age: int,
) -> pd.DataFrame:
    """Collapse a single-year life-table slice so its open band starts at `top_code_age`.

    Original open band starts at the largest age in the table (ω_orig).
    The collapsed open band covers ages [top_code_age, ω_orig+] and has
    L = sum of Lx for x in that range. ex at the collapsed boundary is
    T(top_code_age) / lx(top_code_age) where T(x) = sum of Lx for x ≥ x.
    """
    if top_code_age <= 0:
        raise ValueError("top_code_age must be positive")
    omega_orig = int(lt_sub["age"].max())
    if top_code_age > omega_orig:
        raise ValueError(
            f"top_code_age {top_code_age} exceeds the table's open band age {omega_orig}"
        )
    if top_code_age == omega_orig:
        return lt_sub

    # Closed rows are ages 0..top_code_age - 1; collapsed open is at top_code_age.
    closed = lt_sub[lt_sub["age"] < top_code_age].copy()
    above = lt_sub[lt_sub["age"] >= top_code_age]
    L_open_new = float(above["Lx"].astype(float).sum())
    # T(top_code_age) is the sum of Lx for ages ≥ top_code_age.
    T_top = L_open_new
    lx_top = float(above["lx"].iloc[0])
    ex_new = T_top / lx_top if lx_top > 0 else 0.0

    open_row = lt_sub.iloc[[-1]].copy()
    open_row["age"] = top_code_age
    open_row["age_band"] = f"{top_code_age}+"
    open_row["Lx"] = L_open_new
    open_row["lx"] = lx_top
    open_row["ex"] = ex_new
    # qx and other downstream fields aren't used by survival math; leave as is.

    return pd.concat([closed, open_row], ignore_index=True)


def survival_rates_from_life_table(
    life_table: pd.DataFrame,
    *,
    radix: float = DEFAULT_RADIX,
    min_rows_per_slice: int = 50,
    top_code_age: int | None = None,
) -> pd.DataFrame:
    """Compute single-year survival rates from one or more period life tables.

    Splits `life_table` by (geoid, year_start, sex), computes survival
    rates for each slice, and stacks. Slices with fewer than
    `min_rows_per_slice` rows are skipped — they're almost certainly
    abridged (5-year-banded) tables that this single-year code path
    cannot handle.

    Parameters
    ----------
    top_code_age
        If set, reband each slice so the open band starts at this age
        rather than the table's natural top (typically 100). Used to
        align the survival schedule with population data that has a
        lower top-code (Census SYA and CDC bridged-race top-code at 85).
        Default None preserves the original top.
    """
    required = {"geoid", "year_start", "sex", "age", "age_band", "Lx", "ex"}
    missing = required - set(life_table.columns)
    if missing:
        raise ValueError(
            f"survival_rates_from_life_table: missing required columns {sorted(missing)}"
        )

    frames: list[pd.DataFrame] = []
    for _, sub in life_table.groupby(
        ["geoid", "year_start", "sex"], dropna=False, sort=False
    ):
        if len(sub) < min_rows_per_slice:
            continue
        sub_sorted = sub.sort_values("age").reset_index(drop=True)
        if top_code_age is not None:
            sub_sorted = _reband_to_top_code(sub_sorted, top_code_age)
        frames.append(_single_table_survival(sub_sorted, radix=radix))
    if not frames:
        return pd.DataFrame(columns=SURVIVAL_RATES_COLUMNS)
    return pd.concat(frames, ignore_index=True).reset_index(drop=True)


def reconstruct_Lx_from_closed_survival(
    survival: pd.DataFrame,
    L0: float | None = None,
    *,
    radix: float = DEFAULT_RADIX,
) -> pd.DataFrame:
    """Round-trip check: rebuild Lx from closed survival rates and L(0).

    Closed survival rates and L(0) uniquely determine the Lx column up to
    age ω-1: L(x+1) = L(x) * Sx_closed(x). The boundary and birth rates
    are not used here.

    If `L0` is None, the function uses `radix * S_birth` (which equals
    L(0) for a standard NCHS table).

    Returns long-format DataFrame with columns
    (geoid, year_start, sex, age, Lx_recon).
    """
    rows = []
    for (geoid, year_start, sex), sub in survival.groupby(
        ["geoid", "year_start", "sex"], dropna=False, sort=False
    ):
        if L0 is None:
            birth = sub[sub["band_type"] == "birth"]
            if birth.empty:
                continue
            Lx = float(birth["Sx"].iloc[0]) * radix
        else:
            Lx = L0
        rows.append({"geoid": geoid, "year_start": year_start, "sex": sex,
                     "age": 0, "Lx_recon": Lx})
        closed = sub[sub["band_type"] == "closed"].sort_values("age")
        for _, r in closed.iterrows():
            Lx = Lx * float(r["Sx"])
            rows.append({"geoid": geoid, "year_start": year_start, "sex": sex,
                         "age": int(r["age"]) + 1, "Lx_recon": Lx})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# County schedules: the reference age pattern scaled to published deaths
# ---------------------------------------------------------------------------
#
# Life tables exist for the state, not for counties. A county's deaths
# implied by the state schedule can differ from its published deaths by 30%
# either way. `calibrate_survival_to_deaths` keeps the state's age pattern
# and scales its level per county, the way `popfc.models.fertility` scales
# the national fertility pattern to published births.

_SEXES = ("M", "F")
_SHARE_MALE_AT_BIRTH = 1.05 / 2.05

MORTALITY_CALIBRATION_COLUMNS: list[str] = [
    "geoid", "geography",
    "calibration_years",     # e.g. "2023-2025"; years end July 1
    "n_years",
    "published_deaths",      # summed over the calibration years
    "reference_deaths",      # deaths the unscaled reference schedule implies, same years
    "mortality_scale",       # k: calibrated survival = reference survival ** k
    "reference_geoid", "source", "vintage", "notes",
]


def survival_arrays_by_geoid(
    survival: pd.DataFrame,
    geoids: Sequence[str],
    *,
    top_code_age: int,
    reference_geoid: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Survival as arrays: closed `[geoid, sex, age 0..top-2]`, boundary
    `[geoid, sex]`, birth `[geoid, sex]`; sexes in order M, F.

    With `reference_geoid`, every geoid gets that schedule. Without it, each
    geoid must have its own rows in `survival`.
    """
    def one(geoid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sub = survival[survival["geoid"] == geoid]
        closed, boundary, birth = [], [], []
        for sex in _SEXES:
            d = sub[sub["sex"] == sex]
            c = (d[d["band_type"] == "closed"].set_index("age")["Sx"].astype(float)
                 .reindex(range(top_code_age - 1)))
            b = d[d["band_type"] == "boundary"]
            n = d[d["band_type"] == "birth"]
            if c.isna().any() or len(b) != 1 or len(n) != 1 or int(b["age"].iloc[0]) != top_code_age:
                raise ValueError(
                    f"survival_arrays_by_geoid: schedule {geoid!r} sex {sex!r} is not complete "
                    f"for top code {top_code_age}"
                )
            closed.append(c.to_numpy())
            boundary.append(float(b["Sx"].iloc[0]))
            birth.append(float(n["Sx"].iloc[0]))
        return np.array(closed), np.array(boundary), np.array(birth)

    if reference_geoid is not None:
        c, b, n = one(reference_geoid)
        g = len(geoids)
        return np.tile(c, (g, 1, 1)), np.tile(b, (g, 1)), np.tile(n, (g, 1))
    parts = [one(g) for g in geoids]
    return (np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts]),
            np.stack([p[2] for p in parts]))


def _deaths_inputs(pop_by_age, births, geoids, years, top_code_age, label):
    """Start-of-year population `[geoid, year, sex, age]` and births
    `[geoid, year]` for the years ending July 1 of `years`."""
    n_ages = top_code_age + 1
    starts = [y - 1 for y in years]
    full = pd.MultiIndex.from_product([geoids, starts, _SEXES, range(n_ages)])
    p = pop_by_age[pop_by_age["year"].isin(starts) & pop_by_age["geoid"].isin(geoids)]
    p = p.groupby(["geoid", "year", "sex", "age"])["population"].sum().astype(float).reindex(full)
    if p.isna().any():
        raise ValueError(f"{label}: population missing for (geoid, year, sex, age) {p[p.isna()].index[0]}")
    b = births[births["year"].isin(years) & births["geoid"].isin(geoids)]
    b = b.groupby(["geoid", "year"])["value"].sum().astype(float).reindex(
        pd.MultiIndex.from_product([geoids, years]))
    if b.isna().any():
        raise ValueError(f"{label}: births missing for (geoid, year) {b[b.isna()].index[0]}")
    return (p.to_numpy().reshape(len(geoids), len(years), 2, n_ages),
            b.to_numpy().reshape(len(geoids), len(years)))


def _implied_deaths(pop, births, closed, boundary, birth, scale=None):
    """Deaths `[geoid, year]` when survival is `S ** scale` (`scale` per geoid)."""
    k = np.ones(pop.shape[0]) if scale is None else np.asarray(scale, dtype=float)
    c = closed ** k[:, None, None]
    b = boundary ** k[:, None]
    n = birth ** k[:, None]
    top = pop.shape[-1] - 1
    d_closed = (pop[..., : top - 1] * (1.0 - c[:, None])).sum(axis=(-1, -2))
    d_open = ((pop[..., top - 1] + pop[..., top]) * (1.0 - b[:, None])).sum(axis=-1)
    shares = np.array([_SHARE_MALE_AT_BIRTH, 1.0 - _SHARE_MALE_AT_BIRTH])
    d_birth = births * ((1.0 - n) * shares).sum(axis=-1)[:, None]
    return d_closed + d_open + d_birth


def expected_deaths(
    pop_by_age: pd.DataFrame,
    births: pd.DataFrame,
    survival: pd.DataFrame,
    *,
    years: Sequence[int],
    top_code_age: int = 85,
    reference_geoid: str | None = None,
) -> pd.DataFrame:
    """Deaths a survival schedule implies, per county and year ending July 1.

    Deaths in year y are the people in the July 1, y-1 population who do not
    survive the year, plus the year's births who do not reach July 1.
    `births` holds `geoid`, `year`, `value`. With `reference_geoid` every
    county uses that schedule; without it each uses its own.

    Returns `geoid`, `year`, `expected_deaths`.
    """
    years = [int(y) for y in years]
    geoids = sorted(pop_by_age["geoid"].unique())
    pop, b = _deaths_inputs(pop_by_age, births, geoids, years, top_code_age, "expected_deaths")
    closed, boundary, birth = survival_arrays_by_geoid(
        survival, geoids, top_code_age=top_code_age, reference_geoid=reference_geoid)
    d = _implied_deaths(pop, b, closed, boundary, birth)
    return pd.DataFrame({
        "geoid": np.repeat(geoids, len(years)),
        "year": np.tile(years, len(geoids)),
        "expected_deaths": d.reshape(-1),
    })


def calibrate_survival_to_deaths(
    pop_by_age: pd.DataFrame,
    deaths: pd.DataFrame,
    births: pd.DataFrame,
    survival: pd.DataFrame,
    *,
    years: Sequence[int],
    reference_geoid: str = "36000",
    top_code_age: int = 85,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scale the reference survival schedule so each county's implied deaths
    equal its published deaths over `years`.

    For each county we find one number k such that survival `S(x) ** k`,
    applied to the county's population by sex and age, gives the published
    deaths summed over `years` (years ending July 1). k multiplies the death
    rate at every age by about the same factor: k = 1.15 means death rates
    about 15% above the reference at every age. The reference's age pattern
    is kept.

    `pop_by_age` must be the population the published deaths refer to (all
    residents, institutions included). `deaths` and `births` hold `geoid`,
    `year`, `value`; `vintage` is used for provenance if present.

    Returns `(survival, calibration)`: `SURVIVAL_RATES_COLUMNS` with one
    schedule per county, and `MORTALITY_CALIBRATION_COLUMNS`.
    """
    years = sorted(int(y) for y in years)
    label = "calibrate_survival_to_deaths"
    geoids = sorted(pop_by_age["geoid"].unique())
    pop, b = _deaths_inputs(pop_by_age, births, geoids, years, top_code_age, label)
    d = deaths[deaths["year"].isin(years) & deaths["geoid"].isin(geoids)]
    published = d.groupby(["geoid", "year"])["value"].sum().astype(float).reindex(
        pd.MultiIndex.from_product([geoids, years]))
    if published.isna().any():
        raise ValueError(f"{label}: deaths missing for (geoid, year) {published[published.isna()].index[0]}")
    target = published.to_numpy().reshape(len(geoids), len(years)).sum(axis=1)
    if (target <= 0).any():
        raise ValueError(f"{label}: no published deaths for {geoids[int(np.argmax(target <= 0))]!r}")

    closed, boundary, birth = survival_arrays_by_geoid(
        survival, geoids, top_code_age=top_code_age, reference_geoid=reference_geoid)
    reference = _implied_deaths(pop, b, closed, boundary, birth).sum(axis=1)
    lo, hi = np.full(len(geoids), 0.05), np.full(len(geoids), 20.0)
    for _ in range(60):
        mid = (lo + hi) / 2.0
        low = _implied_deaths(pop, b, closed, boundary, birth, mid).sum(axis=1) < target
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    k = (lo + hi) / 2.0
    if ((k < 0.06) | (k > 19.0)).any():
        raise ValueError(f"{label}: no scale found for {geoids[int(np.argmax((k < 0.06) | (k > 19.0)))]!r}")

    names = pop_by_age.dropna(subset=["geography"]).groupby("geoid")["geography"].last()
    span = f"{years[0]}-{years[-1]}" if len(years) > 1 else f"{years[0]}"
    ref = survival[survival["geoid"] == reference_geoid]
    scale = pd.Series(k, index=geoids)
    out = ref.drop(columns=["geoid", "geography"]).merge(
        pd.DataFrame({"geoid": geoids}), how="cross")
    out["geography"] = out["geoid"].map(names)
    out["Sx"] = (out["Sx"].astype(float) ** out["geoid"].map(scale)).astype("Float64")
    out["vintage"] = out["vintage"].astype(str) + f"_deaths_{span}"
    out["notes"] = (
        f"schedule {reference_geoid} scaled to the county's published deaths, {span}: Sx ** "
        + out["geoid"].map(scale).map("{:.4f}".format)
    )
    out = out[SURVIVAL_RATES_COLUMNS].sort_values(["geoid", "sex", "age"]).reset_index(drop=True)

    vint = (d.groupby("geoid")["vintage"].agg(lambda s: "+".join(sorted(set(s.astype(str)))))
            if "vintage" in d else pd.Series("", index=geoids))
    calibration = pd.DataFrame({
        "geoid": geoids,
        "geography": [names.get(g) for g in geoids],
        "calibration_years": span,
        "n_years": len(years),
        "published_deaths": target,
        "reference_deaths": reference,
        "mortality_scale": k,
        "reference_geoid": reference_geoid,
        "source": "census_pep deaths; " + str(ref["source"].iloc[0]) + " schedule",
        "vintage": [vint.get(g, "") for g in geoids],
        "notes": "" if len(years) == years[-1] - years[0] + 1 else
                 "years used: " + ",".join(str(y) for y in years),
    })
    return out, calibration[MORTALITY_CALIBRATION_COLUMNS]
