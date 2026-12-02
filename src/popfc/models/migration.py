"""Age-and-sex-specific net migration rates by the residual method.

For a county-year pair (t, t+1), the residual method backs out net migration
by age and sex from the observed population:

    M(x+1, t+1) = P_obs(x+1, t+1)  −  P(x, t) × S(x)             (closed)
    M(ω,   t+1) = P_obs(ω, t+1)    − [P(ω-1, t) + P(ω, t)] × S_b (open)

Then rates are computed relative to the source-age population:

    m(x → x+1) = M(x+1, t+1) / P(x, t)            (closed)
    m(ω-1, ω → ω) = M(ω, t+1) / [P(ω-1, t) + P(ω, t)]   (open)

In the cohort-component engine these rates are applied additively to
survival:

    new_P[x+1] = P(x, t) × (S(x) + m(x))                          (closed)
    new_P[ω]   = (P(ω-1, t) + P(ω, t)) × (S_b + m_boundary)       (open)

so net migration can be thought of as a survival "bonus" (positive) or
"penalty" (negative).

## Top-code matching

Census SYA and CDC bridged-race population data top-code at age 85. NCHS
NVSR life tables top-code at 100. This module always operates with a
rebanded survival schedule whose open band matches the population data's
top-code (`top_code_age=85` by default), using
`survival_rates_from_life_table(..., top_code_age=85)`.

## Smoothing / noise

Single-year residuals are noisy at the county level — a fifteen-person
net migration into age 23 in a county of 60,000 has a rate of < 0.001
relative to the source-age population. We average rates across all
available year-pairs to reduce variance. Heavier smoothing (e.g., 5-year
moving average over age) is intentionally NOT applied here; the engine
or its caller can layer that on if needed.

## Babies (age 0)

Net migration of newborns is computed as a residual against
births × birth-survival, but births by sex are not directly observed
(only total births). For simplicity this module skips age 0 entirely;
the engine assumes zero net migration for newborns. Empirically this
is small.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

NET_MIGRATION_RATES_COLUMNS: list[str] = [
    "geoid",
    "geography",
    "year_basis",       # human-readable description of which year-pairs went in
    "sex",
    "band_type",        # "closed" | "boundary"
    "age",              # destination age (x+1 for closed, ω for boundary)
    "source_age",       # source age at year t (x for closed, sentinel for boundary)
    "m_rate",           # nullable Float64 — per-source-person rate (can be ±)
    "n_year_pairs",     # Int64 — how many year-pairs were averaged
    "notes",
]


# ---------------------------------------------------------------------------
# Core residual computation (one year-pair, one sex, one county)
# ---------------------------------------------------------------------------

def _residual_one_pair(
    P_t: pd.Series,            # index = age, values = population at time t
    P_tp1: pd.Series,          # index = age, values = population at time t+1
    closed_survival: pd.Series, # index = age (source), values = S(x→x+1)
    S_boundary: float,
    top_code_age: int,
) -> pd.DataFrame:
    """Return long-format M_count and m_rate rows for one (geoid, sex, year-pair)."""
    rows = []
    # Closed transitions: x → x+1 for x in 0..top_code_age-2
    for source_age in range(0, top_code_age - 1):
        dest_age = source_age + 1
        if source_age not in P_t.index or dest_age not in P_tp1.index:
            continue
        if source_age not in closed_survival.index:
            continue
        P_src = float(P_t.loc[source_age])
        if P_src <= 0:
            continue
        Sx = float(closed_survival.loc[source_age])
        M = float(P_tp1.loc[dest_age]) - P_src * Sx
        rows.append({
            "band_type": "closed",
            "age": dest_age,
            "source_age": source_age,
            "m_rate": M / P_src,
        })
    # Boundary: P(ω-1) + P(ω) → P(ω)
    if (top_code_age - 1) in P_t.index and top_code_age in P_t.index and top_code_age in P_tp1.index:
        P_src = float(P_t.loc[top_code_age - 1]) + float(P_t.loc[top_code_age])
        if P_src > 0:
            M = float(P_tp1.loc[top_code_age]) - P_src * S_boundary
            rows.append({
                "band_type": "boundary",
                "age": top_code_age,
                "source_age": top_code_age - 1,  # sentinel: pair (ω-1, ω)
                "m_rate": M / P_src,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Frame-level builder
# ---------------------------------------------------------------------------

def build_net_migration_rates(
    pop_by_age: pd.DataFrame,
    survival: pd.DataFrame,
    *,
    top_code_age: int = 85,
    state_geoid: str = "36000",
) -> pd.DataFrame:
    """Compute net migration rates per (geoid, sex, age) from year-pairs.

    Parameters
    ----------
    pop_by_age
        Long-format population by single year of age. Must contain
        `geoid`, `year`, `sex`, `age`, `population`. Should already be
        filtered to the relevant `kind` (e.g., 'estimate') by the caller.
    survival
        SURVIVAL_RATES_COLUMNS frame. The function uses one row per
        (sex, age) for `band_type='closed'` plus one boundary per sex.
        Survival rates are expected to be associated with `state_geoid`
        (default: NY state 36000) and applied uniformly across all
        counties — county-specific mortality refinement is a Phase-4
        consideration.
    top_code_age
        Open-band top code (default 85, matching Census SYA / CDC).
    state_geoid
        Which row of `survival` carries the rates to apply.

    Returns
    -------
    NET_MIGRATION_RATES_COLUMNS frame, one row per (geoid, sex, age),
    with `m_rate` averaged across all year-pairs in `pop_by_age`.
    """
    # Subset survival to the state's rates.
    surv = survival[survival["geoid"] == state_geoid].copy()
    if surv.empty:
        raise ValueError(f"build_net_migration_rates: no survival rows for geoid={state_geoid!r}")

    # Per-sex lookups.
    closed_by_sex: dict[str, pd.Series] = {}
    boundary_by_sex: dict[str, float] = {}
    for sex, sub in surv.groupby("sex"):
        closed = sub[sub["band_type"] == "closed"].set_index("age")["Sx"].astype(float)
        boundary_rows = sub[sub["band_type"] == "boundary"]
        if boundary_rows.empty:
            continue
        closed_by_sex[sex] = closed
        boundary_by_sex[sex] = float(boundary_rows["Sx"].iloc[0])

    # Year-pair iterator: per (geoid, sex), use successive observed years.
    out_rows: list[pd.DataFrame] = []
    grouped = pop_by_age.groupby(["geoid", "sex"], dropna=False, sort=False)
    for (geoid, sex), gsub in grouped:
        if sex not in closed_by_sex:
            continue
        gsub = gsub.sort_values(["year", "age"])
        years = sorted(gsub["year"].unique())
        if len(years) < 2:
            continue
        geog = gsub["geography"].iloc[0]
        pair_frames = []
        for y_t, y_tp1 in zip(years, years[1:]):
            if y_tp1 - y_t != 1:
                continue  # only consecutive years
            P_t = gsub[gsub["year"] == y_t].set_index("age")["population"].astype("Float64")
            P_tp1 = gsub[gsub["year"] == y_tp1].set_index("age")["population"].astype("Float64")
            df = _residual_one_pair(
                P_t, P_tp1,
                closed_by_sex[sex], boundary_by_sex[sex],
                top_code_age,
            )
            if df.empty:
                continue
            df["year_pair"] = f"{y_t}-{y_tp1}"
            pair_frames.append(df)
        if not pair_frames:
            continue
        all_pairs = pd.concat(pair_frames, ignore_index=True)
        # Average across pairs.
        avg = (
            all_pairs.groupby(["band_type", "age", "source_age"], as_index=False)
            .agg(
                m_rate=("m_rate", "mean"),
                n_year_pairs=("year_pair", "nunique"),
            )
        )
        avg["geoid"] = geoid
        avg["geography"] = geog
        avg["sex"] = sex
        years_used = sorted(all_pairs["year_pair"].unique())
        avg["year_basis"] = f"avg of {len(years_used)} pairs: {','.join(years_used)}"
        avg["notes"] = ""
        out_rows.append(avg)

    if not out_rows:
        return pd.DataFrame(columns=NET_MIGRATION_RATES_COLUMNS)

    out = pd.concat(out_rows, ignore_index=True)
    out["m_rate"] = out["m_rate"].astype("Float64")
    out["n_year_pairs"] = out["n_year_pairs"].astype("Int64")
    # Reorder.
    return out[NET_MIGRATION_RATES_COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Historical reference periods (for scenario construction)
# ---------------------------------------------------------------------------

# Output columns for the per-county reference-period summary returned by
# `historical_reference_periods()`.
REFERENCE_PERIOD_COLUMNS: list[str] = [
    "geoid",            # 5-char county FIPS
    "geography",        # human-readable county name
    "window_kind",      # "current" | "baseline" | "best" | "worst"
    "year_start",       # first year of the window (inclusive)
    "year_end",         # last year of the window (inclusive)
    "n_years",          # number of years in the window (window_years if data is complete)
    "avg_rate",         # average annual net migration as a fraction of mid-year pop
    "notes",            # free-form
]


# ---------------------------------------------------------------------------
# Windowed, pooled rates with international migration removed
# ---------------------------------------------------------------------------

_SEXES = ("M", "F")


def _window_arrays(
    pop_by_age: pd.DataFrame,
    survival: pd.DataFrame,
    international: pd.DataFrame | None,
    *,
    launch_year: int,
    window: int,
    top_code_age: int,
    state_geoid: str,
    label: str,
):
    """Population and international migrants as [county, year, sex, age]
    arrays for `launch_year - window .. launch_year`, plus survival arrays."""
    if window < 1:
        raise ValueError(f"{label}: window must be at least 1")
    years = np.arange(launch_year - window, launch_year + 1)
    n_ages = top_code_age + 1
    geoids = np.array(sorted(pop_by_age["geoid"].unique()))
    full = pd.MultiIndex.from_product(
        [geoids, years, _SEXES, range(n_ages)], names=["geoid", "year", "sex", "age"])

    def to_array(frame: pd.DataFrame, column: str, *, required: bool) -> np.ndarray:
        d = frame[frame["year"].isin(years) & frame["geoid"].isin(geoids)]
        s = d.groupby(["geoid", "year", "sex", "age"])[column].sum().astype(float).reindex(full)
        if required and s.isna().any():
            raise ValueError(
                f"{label}: population is not complete for {years[0]}-{years[-1]}; "
                f"first missing (geoid, year, sex, age): {s[s.isna()].index[0]}"
            )
        return s.fillna(0.0).to_numpy().reshape(len(geoids), len(years), len(_SEXES), n_ages)

    pop = to_array(pop_by_age, "population", required=True)
    intl = (np.zeros_like(pop) if international is None
            else to_array(international, "migrants", required=False))

    surv = survival[survival["geoid"] == state_geoid]
    closed, boundary = [], []
    for sex in _SEXES:
        d = surv[surv["sex"] == sex]
        c = (d[d["band_type"] == "closed"].set_index("age")["Sx"].astype(float)
             .reindex(range(top_code_age - 1)))
        b = d[d["band_type"] == "boundary"]
        if c.isna().any() or len(b) != 1 or int(b["age"].iloc[0]) != top_code_age:
            raise ValueError(
                f"{label}: survival schedule {state_geoid!r} sex {sex!r} is not complete "
                f"for top code {top_code_age}"
            )
        closed.append(c.to_numpy())
        boundary.append(float(b["Sx"].iloc[0]))
    names = pop_by_age.dropna(subset=["geography"]).groupby("geoid")["geography"].last()
    return geoids, names, years, pop, intl, np.array(closed), np.array(boundary)


def build_windowed_migration_rates(
    pop_by_age: pd.DataFrame,
    survival: pd.DataFrame,
    *,
    launch_year: int,
    window: int,
    international: pd.DataFrame | None = None,
    top_code_age: int = 85,
    state_geoid: str = "36000",
) -> pd.DataFrame:
    """Net migration rates pooled over the `window` year-pairs ending at
    `launch_year`, with international migrants removed first.

    For each county, sex, and source age x the rate is

        m(x) = sum_t [P(x+1, t+1) - I(x+1, t+1)] / sum_t P(x, t)  -  S(x)

    summed over the year-pairs t -> t+1 in the window. Dividing the sums
    (instead of averaging yearly ratios) weights each year by the size of
    the cohort, so a year with 3 people in a cell cannot swing the rate the
    way a year with 30 can.

    `international` (`geoid`, `year`, `sex`, `age`, `migrants`; year ending
    July 1, age at the end of the year) is the net international migration
    to take out; a missing county-year counts as zero. With it, `m` is the
    domestic rate and the forecast must add international migrants back as
    people (`project_one_county(..., international=...)`). Without it, `m`
    is total net migration.

    Returns `NET_MIGRATION_RATES_COLUMNS`. A cell whose source population is
    zero in every year gets `m = 0`.
    """
    geoids, names, years, pop, intl, s_closed, s_boundary = _window_arrays(
        pop_by_age, survival, international, launch_year=launch_year, window=window,
        top_code_age=top_code_age, state_geoid=state_geoid,
        label="build_windowed_migration_rates",
    )
    n_ages = top_code_age + 1
    p0, p1 = pop[:, :-1], pop[:, 1:] - intl[:, 1:]
    src = p0[..., : n_ages - 2].sum(axis=1)
    dst = p1[..., 1: n_ages - 1].sum(axis=1)
    bsrc = (p0[..., n_ages - 2] + p0[..., n_ages - 1]).sum(axis=1)
    bdst = p1[..., n_ages - 1].sum(axis=1)
    m_closed = np.where(src > 0, dst / np.where(src > 0, src, 1.0) - s_closed, 0.0)
    m_boundary = np.where(bsrc > 0, bdst / np.where(bsrc > 0, bsrc, 1.0) - s_boundary, 0.0)

    basis = f"pooled over {window} pairs, {years[0]}-{years[1]} through {years[-2]}-{years[-1]}"
    notes = "international migration removed (domestic rate)" if international is not None else ""
    n_g, n_src = len(geoids), n_ages - 2
    closed = pd.DataFrame({
        "geoid": np.repeat(geoids, len(_SEXES) * n_src),
        "sex": np.tile(np.repeat(_SEXES, n_src), n_g),
        "band_type": "closed",
        "age": np.tile(np.arange(1, n_ages - 1), n_g * len(_SEXES)),
        "source_age": np.tile(np.arange(0, n_src), n_g * len(_SEXES)),
        "m_rate": m_closed.reshape(-1),
    })
    boundary = pd.DataFrame({
        "geoid": np.repeat(geoids, len(_SEXES)),
        "sex": np.tile(_SEXES, n_g),
        "band_type": "boundary",
        "age": top_code_age,
        "source_age": top_code_age - 1,
        "m_rate": m_boundary.reshape(-1),
    })
    out = pd.concat([closed, boundary], ignore_index=True)
    out["geography"] = out["geoid"].map(names)
    out["year_basis"] = basis
    out["n_year_pairs"] = window
    out["notes"] = notes
    out["m_rate"] = out["m_rate"].astype("Float64")
    out["n_year_pairs"] = out["n_year_pairs"].astype("Int64")
    return (out[NET_MIGRATION_RATES_COLUMNS]
            .sort_values(["geoid", "sex", "band_type", "age"]).reset_index(drop=True))


RESIDUAL_BY_YEAR_COLUMNS: list[str] = [
    "geoid", "geography", "year",          # year the pair ends (July 1)
    "start_population",                    # all ages, July 1 of the year before
    "net_migrants",                        # residual, ages 1 and over at the end of the year
    "international_migrants",              # the part removed, same ages
    "domestic_migrants",                   # net_migrants - international_migrants
]


def residual_migration_by_year(
    pop_by_age: pd.DataFrame,
    survival: pd.DataFrame,
    *,
    launch_year: int,
    window: int,
    international: pd.DataFrame | None = None,
    top_code_age: int = 85,
    state_geoid: str = "36000",
) -> pd.DataFrame:
    """Net migrants implied by each year-pair in the window, per county.

    `net_migrants` is the end population aged 1 and over minus the start
    population survived one year. A county whose death rates differ from
    the schedule's shows the difference here. `domestic_migrants` is what
    `build_windowed_migration_rates` turns into rates.
    """
    geoids, names, years, pop, intl, s_closed, s_boundary = _window_arrays(
        pop_by_age, survival, international, launch_year=launch_year, window=window,
        top_code_age=top_code_age, state_geoid=state_geoid, label="residual_migration_by_year",
    )
    n_ages = top_code_age + 1
    p0, p1 = pop[:, :-1], pop[:, 1:]
    closed = p1[..., 1: n_ages - 1] - p0[..., : n_ages - 2] * s_closed
    boundary = p1[..., n_ages - 1] - (p0[..., n_ages - 2] + p0[..., n_ages - 1]) * s_boundary
    net = closed.sum(axis=(-1, -2)) + boundary.sum(axis=-1)
    i = intl[:, 1:, :, 1:].sum(axis=(-1, -2))
    out = pd.DataFrame({
        "geoid": np.repeat(geoids, window),
        "year": np.tile(years[1:], len(geoids)),
        "start_population": p0.sum(axis=(-1, -2)).reshape(-1),
        "net_migrants": net.reshape(-1),
        "international_migrants": i.reshape(-1),
    })
    out["domestic_migrants"] = out["net_migrants"] - out["international_migrants"]
    out["geography"] = out["geoid"].map(names)
    return out[RESIDUAL_BY_YEAR_COLUMNS]


def migration_reference_windows(
    by_year: pd.DataFrame,
    *,
    span: int = 5,
    column: str = "domestic_migrants",
) -> pd.DataFrame:
    """The whole window and its best and worst `span`-year stretches.

    `by_year` is `RESIDUAL_BY_YEAR_COLUMNS`. A stretch's rate is its summed
    migrants divided by its summed start populations. Returns
    `REFERENCE_PERIOD_COLUMNS` with `window_kind` "baseline" (all years),
    "best", and "worst". Adding `best - baseline` to every age's rate moves
    the county's migration to the level of its best stretch and leaves the
    age pattern alone.
    """
    rows = []
    for geoid, g in by_year.sort_values("year").groupby("geoid"):
        years = g["year"].to_numpy()
        mig = g[column].astype(float).to_numpy()
        popn = g["start_population"].astype(float).to_numpy()
        if len(years) < span or (np.diff(years) != 1).any():
            raise ValueError(
                f"migration_reference_windows: {geoid} needs {span} or more consecutive years")
        csum_m = np.concatenate([[0.0], np.cumsum(mig)])
        csum_p = np.concatenate([[0.0], np.cumsum(popn)])
        rates = (csum_m[span:] - csum_m[:-span]) / (csum_p[span:] - csum_p[:-span])
        picks = {
            "baseline": (0, len(years) - 1, mig.sum() / popn.sum()),
            "best": (int(rates.argmax()), int(rates.argmax()) + span - 1, float(rates.max())),
            "worst": (int(rates.argmin()), int(rates.argmin()) + span - 1, float(rates.min())),
        }
        for kind, (i0, i1, rate) in picks.items():
            rows.append({
                "geoid": geoid, "geography": g["geography"].iloc[0], "window_kind": kind,
                "year_start": int(years[i0]), "year_end": int(years[i1]),
                "n_years": i1 - i0 + 1, "avg_rate": float(rate),
                "notes": f"{column} / start population, years ending July 1",
            })
    out = pd.DataFrame(rows)
    out["avg_rate"] = out["avg_rate"].astype("Float64")
    for c in ("year_start", "year_end", "n_years"):
        out[c] = out[c].astype("Int64")
    return out[REFERENCE_PERIOD_COLUMNS]


def historical_reference_periods(
    components: pd.DataFrame,
    population: pd.DataFrame,
    *,
    window_years: int = 5,
    start_year: int = 2010,
    end_year: int | None = None,
    geoids: list[str] | None = None,
) -> pd.DataFrame:
    """Find per-county best/worst/current rolling-window net migration averages.

    For each county, computes annual net migration as a fraction of mid-year
    population (using PEP's published `net_mig` measure and the reconciled
    annual totals), then identifies three reference windows of `window_years`:

    - **current**: the most recent complete window in the data
    - **best**:    the window with the highest (most positive / least negative)
                   average rate over the eligible range
    - **worst**:   the window with the lowest average rate

    These are used to construct scenario knobs that anchor projections to
    historical experience rather than arbitrary multipliers.

    Parameters
    ----------
    components
        Long-format components frame (`COMPONENTS_LONG_COLUMNS`). Must
        contain rows with `measure == "net_mig"` (counts).
    population
        Reconciled annual population frame (`POP_LONG_COLUMNS`). Used as
        the denominator for rates and to compute mid-year averages.
    window_years
        Window size in years (default 5). Windows are inclusive on both
        ends; a 5-year window covers years y, y+1, ..., y+4.
    start_year
        Earliest year a window may start (default 2010).
    end_year
        Latest year that may appear in a window. Default: max year in
        `components` with `net_mig` data.
    geoids
        Restrict to specific counties. Default: every county that has at
        least `window_years` years of net_mig data.

    Returns
    -------
    DataFrame conforming to `REFERENCE_PERIOD_COLUMNS`, three rows per
    geoid (current, best, worst). When the data is too sparse for a
    county (fewer than `window_years` complete years), that county is
    omitted from the output.
    """
    nm = components[components["measure"] == "net_mig"][
        ["geoid", "geography", "year", "value"]
    ].rename(columns={"value": "net_mig"}).copy()
    nm["net_mig"] = nm["net_mig"].astype("Float64")
    nm = nm.dropna(subset=["net_mig"])

    pop = population[["geoid", "year", "population"]].copy()
    pop["population"] = pop["population"].astype("Float64")
    pop = pop.dropna(subset=["population"]).sort_values(["geoid", "year"])
    pop["pop_prev"] = pop.groupby("geoid")["population"].shift(1)
    pop["mid_pop"] = (pop["population"] + pop["pop_prev"]) / 2.0

    df = nm.merge(pop[["geoid", "year", "mid_pop"]], on=["geoid", "year"], how="inner")
    df["mig_rate"] = df["net_mig"].astype("Float64") / df["mid_pop"]
    df = df.dropna(subset=["mig_rate"])

    if end_year is None:
        end_year = int(df["year"].max())

    df = df[(df["year"] >= start_year) & (df["year"] <= end_year)].copy()

    if geoids is not None:
        df = df[df["geoid"].isin(geoids)].copy()

    out_rows: list[dict] = []
    for geoid, gsub in df.groupby("geoid"):
        gsub = gsub.sort_values("year").reset_index(drop=True)
        years = gsub["year"].to_numpy()
        rates = gsub["mig_rate"].astype(float).to_numpy()
        geog = gsub["geography"].iloc[0]
        n = len(years)
        if n < window_years:
            continue
        # Build rolling-window averages keyed by the window's start year.
        windows = []
        for i in range(n - window_years + 1):
            start = int(years[i])
            stop = int(years[i + window_years - 1])
            # Require the window to be contiguous (no missing years between
            # start and stop) — otherwise the average isn't comparable.
            if stop - start != window_years - 1:
                continue
            avg = float(rates[i : i + window_years].mean())
            windows.append((start, stop, avg))
        if not windows:
            continue

        # Current = the window that ends latest.
        current = max(windows, key=lambda w: w[1])
        # Best = highest avg (most positive); worst = lowest.
        best = max(windows, key=lambda w: w[2])
        worst = min(windows, key=lambda w: w[2])

        for kind, (s, e, avg) in [("current", current), ("best", best), ("worst", worst)]:
            out_rows.append({
                "geoid": geoid,
                "geography": geog,
                "window_kind": kind,
                "year_start": s,
                "year_end": e,
                "n_years": window_years,
                "avg_rate": avg,
                "notes": "",
            })

    if not out_rows:
        return pd.DataFrame(columns=REFERENCE_PERIOD_COLUMNS)
    out = pd.DataFrame(out_rows)
    out["avg_rate"] = out["avg_rate"].astype("Float64")
    out["year_start"] = out["year_start"].astype("Int64")
    out["year_end"] = out["year_end"].astype("Int64")
    out["n_years"] = out["n_years"].astype("Int64")
    return out[REFERENCE_PERIOD_COLUMNS].reset_index(drop=True)
