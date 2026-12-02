"""Launch-year population for the cohort-component forecast, with provenance.

## The rule

The forecast launches from the **latest year for which the Census Bureau
has published a county total**, and the launch population always sums to
that published total. Where the newest age × sex detail lags the newest
total, this module fills the gap with a labeled estimate instead of
falling back to an older launch year.

Three cases, recorded per row in `value_status`:

- ``observed`` — the Census Bureau published age × sex detail for the
  launch year and it already sums to the published total. We use it
  unchanged.
- ``controlled`` — the Census Bureau published detail for the launch
  year, but it sums to a different total (for example, the detail comes
  from an older vintage than the total). We scale every cell by one
  factor so the detail sums to the published total.
- ``estimated`` — no published detail exists for the launch year. We age
  the latest published detail forward with the cohort-component engine,
  then scale it to the published total.

In every case the county total is the Census Bureau's number. Only the
age × sex split can be ours.

## Provenance

Every output row carries the value the forecast uses (`population`), the
value before scaling (`raw_population`), the scaling factor, the control
total and its source/vintage, and the year/source/vintage of the detail
it started from. `launch_summary` collapses that to one row per county.
`component_coverage` reports, per county and component of change, the
latest published year, so a missing component cannot pass silently.

## Components of change

`build_component_history` gives every county a complete set of
components of change (births, deaths, migration) through the launch
year. Published Census Bureau values pass through as ``observed``. For a
year the Census Bureau has not published, it fills the gap:

- population change is the difference of two published totals
  (``controlled``);
- births and deaths are the last value carried forward (``estimated``);
- net migration is population change minus natural change
  (``estimated``), so the components still add up to the published
  totals;
- international migration is the last value carried forward and
  domestic migration is the remainder (``estimated``; a weak split).

Notebook 13 tests these rules against published values. It also tests
an alternative for births and deaths, `adjust_for_age_structure=True`,
which scales the last value by the change in the events that fixed rates
imply for the county's population. On 2022-2025 data the alternative
does worse, because falling birth and death rates outweigh ageing.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

from popfc.models.cohort_component import project_one_county
from popfc.models.fertility import reference_asfr_schedule

STATUS_OBSERVED = "observed"
STATUS_CONTROLLED = "controlled"
STATUS_ESTIMATED = "estimated"

LAUNCH_POPULATION_COLUMNS: list[str] = [
    "state_fips",
    "county_fips",
    "geoid",
    "geography",
    "year",             # launch year (July 1)
    "sex",              # "F" | "M"
    "age",              # int 0..top code
    "age_top_coded",
    "population",       # Float64 — the value the forecast launches from
    "value_status",     # "observed" | "controlled" | "estimated"
    "method",           # how we produced `population`
    "raw_population",   # Float64 — value before scaling to the control total
    "control_factor",   # control_total / sum(raw_population) for the county
    "control_total",    # published county total the detail sums to
    "control_source",
    "control_vintage",
    "detail_year",      # year of the published detail we started from
    "detail_source",
    "detail_vintage",
    "source",           # detail source if observed, else "popfc_launch"
    "vintage",
    "notes",            # plain-language account of how we built the row
]

LAUNCH_SUMMARY_COLUMNS: list[str] = [
    "geoid",
    "geography",
    "year",
    "population",
    "value_status",
    "method",
    "raw_total",
    "control_total",
    "control_factor",
    "control_source",
    "control_vintage",
    "detail_year",
    "detail_source",
    "detail_vintage",
    "notes",
]

COMPONENT_COVERAGE_COLUMNS: list[str] = [
    "geoid",
    "geography",
    "measure",
    "source",
    "vintage",
    "latest_year",
    "launch_year",
    "covers_launch_year",
    "launch_value",
]

COMPONENT_HISTORY_MEASURES: tuple[str, ...] = (
    "births",
    "deaths",
    "natural_change",
    "domestic_mig",
    "international_mig",
    "net_mig",
    "residual",
    "pop_change",
)

LAUNCH_COMPONENT_COLUMNS: list[str] = [
    "state_fips",
    "county_fips",
    "geoid",
    "geography",
    "year",             # year ending July 1
    "measure",          # one of COMPONENT_HISTORY_MEASURES
    "value",            # Float64 — persons
    "value_status",     # "observed" | "controlled" | "estimated"
    "method",           # how we produced `value`
    "source",           # publisher if observed, else "popfc_launch"
    "vintage",
    "notes",            # plain-language account for filled rows
]

METHOD_PUBLISHED = "published"
METHOD_AGE_ADJUSTED = "last_value_adjusted_for_age_structure"
METHOD_CARRIED = "last_value_carried_forward"
METHOD_TOTAL_DIFFERENCE = "difference_of_published_totals"
METHOD_BIRTHS_MINUS_DEATHS = "births_minus_deaths"
METHOD_NET_RESIDUAL = "population_change_minus_natural_change"
METHOD_NET_MINUS_INTERNATIONAL = "net_minus_international"
METHOD_ASSUMED_ZERO = "assumed_zero"

# An ager takes (geoid, population frame for year t, t) and returns the
# population frame for year t+1 plus a short description of the rates used.
Ager = Callable[[str, pd.DataFrame, int], tuple[pd.DataFrame, str]]

DEFAULT_COMPONENT_MEASURES: tuple[str, ...] = (
    "births",
    "deaths",
    "domestic_mig",
    "international_mig",
    "net_mig",
)


def latest_published_total_year(
    totals: pd.DataFrame,
    geoids: Iterable[str] | None = None,
) -> int:
    """Return the latest year for which every requested county has a total.

    `totals` is the reconciled series (`population_reconciled.parquet`).
    Using the minimum across counties of each county's latest year keeps
    one launch year for the whole run even if a county is missing a year.
    """
    t = totals if geoids is None else totals[totals["geoid"].isin(list(geoids))]
    if t.empty:
        raise ValueError("latest_published_total_year: no totals for the requested geoids")
    return int(t.groupby("geoid")["year"].max().min())


def make_engine_ager(
    survival: pd.DataFrame,
    asfr: pd.DataFrame,
    net_mig: pd.DataFrame,
    *,
    survival_geoid_for: Callable[[str], str] = lambda geoid: "36000",
    top_code_age: int = 85,
    international: pd.DataFrame | None = None,
) -> Ager:
    """Build an ager that advances one county one year with the forecast engine.

    The ager uses the same survival and net-migration rates as the
    forecast and the latest county ASFR schedule dated on or before the
    year it ages from. When `net_mig` holds domestic rates, pass
    `international` (`geoid`, `year`, `sex`, `age`, `migrants`) so the
    ager adds those people too.
    """

    def age_one_year(geoid: str, pop: pd.DataFrame, year: int) -> tuple[pd.DataFrame, str]:
        asfr_g = asfr[(asfr["geoid"] == geoid) & (asfr["year"] <= year)]
        if asfr_g.empty:
            raise ValueError(f"make_engine_ager: no ASFR for {geoid} on or before {year}")
        asfr_year = int(asfr_g["year"].max())
        asfr_c = asfr_g[asfr_g["year"] == asfr_year][["age", "asfr_per_1000"]]
        survival_geoid = survival_geoid_for(geoid)
        out = project_one_county(
            pop, year, year + 1,
            survival=survival, asfr=asfr_c, net_mig=net_mig,
            geoid=geoid, survival_geoid=survival_geoid, net_mig_geoid=geoid,
            top_code_age=top_code_age, international=international,
        )
        aged = out[out["year"] == year + 1][["sex", "age", "population"]].reset_index(drop=True)
        basis = net_mig.loc[net_mig["geoid"] == geoid, "year_basis"]
        mig_basis = str(basis.iloc[0]) if len(basis) else "unknown"
        rates = (
            f"survival geoid {survival_geoid}; ASFR {asfr_year}; "
            f"net migration {mig_basis}"
        )
        return aged, rates

    return age_one_year


def _one_value(series: pd.Series, what: str, geoid: str) -> str:
    values = series.dropna().astype(str).unique()
    if len(values) != 1:
        raise ValueError(f"launch: expected one {what} for {geoid}, got {list(values)}")
    return values[0]


def build_launch_population(
    detail: pd.DataFrame,
    totals: pd.DataFrame,
    *,
    geoids: Iterable[str] | None = None,
    launch_year: int | None = None,
    ager: Ager | None = None,
    top_code_age: int = 85,
) -> pd.DataFrame:
    """Build the launch-year age × sex population, footed to published totals.

    Parameters
    ----------
    detail
        Published July-1 age × sex estimates, long format, one source and
        vintage per (geoid, year). Needs `geoid`, `geography`, `year`,
        `sex`, `age`, `population`, `source`, `vintage`.
    totals
        Reconciled county totals (`population_reconciled.parquet`): one
        row per (geoid, year) with `population`, `source`, `vintage`.
    geoids
        Counties to build. Default: every county in `detail`.
    launch_year
        Default: `latest_published_total_year(totals, geoids)`.
    ager
        Required only when a county's latest detail year is before the
        launch year. See `make_engine_ager`.

    Returns
    -------
    LAUNCH_POPULATION_COLUMNS frame, one row per (geoid, sex, age).
    """
    geoid_list = sorted(detail["geoid"].unique()) if geoids is None else list(geoids)
    if launch_year is None:
        launch_year = latest_published_total_year(totals, geoid_list)

    frames: list[pd.DataFrame] = []
    for geoid in geoid_list:
        d = detail[(detail["geoid"] == geoid) & (detail["year"] <= launch_year)]
        if d.empty:
            raise ValueError(f"launch: no age × sex detail for {geoid} on or before {launch_year}")
        detail_year = int(d["year"].max())
        d = d[d["year"] == detail_year]
        if d.duplicated(["sex", "age"]).any():
            raise ValueError(
                f"launch: {geoid} {detail_year} has more than one detail row per "
                "(sex, age); pass one source and vintage per year"
            )
        detail_source = _one_value(d["source"], "detail source", geoid)
        detail_vintage = _one_value(d["vintage"], "detail vintage", geoid)
        geography = _one_value(d["geography"], "geography", geoid)

        ctl = totals[(totals["geoid"] == geoid) & (totals["year"] == launch_year)]
        if len(ctl) != 1:
            raise ValueError(
                f"launch: expected one published total for {geoid} in {launch_year}, got {len(ctl)}"
            )
        control_total = float(ctl["population"].iloc[0])
        control_source = str(ctl["source"].iloc[0])
        control_vintage = str(ctl["vintage"].iloc[0])

        pop = d[["sex", "age", "population"]].copy()
        pop["population"] = pop["population"].astype(float)
        rate_notes: list[str] = []
        for year in range(detail_year, launch_year):
            if ager is None:
                raise ValueError(
                    f"launch: {geoid} detail ends in {detail_year} but the launch year is "
                    f"{launch_year}; pass an ager (see make_engine_ager) to fill the gap"
                )
            pop, rates = ager(geoid, pop.assign(geography=geography), year)
            rate_notes.append(f"{year}→{year + 1}: {rates}")

        raw_total = float(pop["population"].sum())
        factor = control_total / raw_total
        gap = launch_year - detail_year
        detail_label = f"{detail_source} {detail_vintage} 7/1/{detail_year} detail"
        control_label = (
            f"{control_source} {control_vintage} 7/1/{launch_year} total {control_total:,.0f}"
        )
        if gap == 0 and np.isclose(raw_total, control_total, rtol=0, atol=0.5):
            status, method, factor = STATUS_OBSERVED, "published_detail", 1.0
            notes = f"{detail_label} used unchanged; it sums to the {control_label}."
            source, vintage = detail_source, detail_vintage
        elif gap == 0:
            status, method = STATUS_CONTROLLED, "published_detail_scaled_to_total"
            notes = (
                f"{detail_label} sums to {raw_total:,.0f}; we scaled every cell by "
                f"{factor:.6f} to match the {control_label}."
            )
            source, vintage = "popfc_launch", f"{detail_vintage}+{control_vintage}"
        else:
            status, method = STATUS_ESTIMATED, f"aged_forward_{gap}yr_scaled_to_total"
            notes = (
                f"{detail_label} aged forward {gap} year(s) with the popfc "
                f"cohort-component engine ({'; '.join(rate_notes)}), giving "
                f"{raw_total:,.1f}; we then scaled every cell by {factor:.6f} to match "
                f"the {control_label}."
            )
            source, vintage = "popfc_launch", f"{detail_vintage}+{control_vintage}"

        out = pop.reset_index(drop=True).rename(columns={"population": "raw_population"})
        out["population"] = out["raw_population"] * factor
        out["state_fips"] = geoid[:2]
        out["county_fips"] = geoid[2:]
        out["geoid"] = geoid
        out["geography"] = geography
        out["year"] = launch_year
        out["age_top_coded"] = out["age"] == top_code_age
        out["value_status"] = status
        out["method"] = method
        out["control_factor"] = factor
        out["control_total"] = control_total
        out["control_source"] = control_source
        out["control_vintage"] = control_vintage
        out["detail_year"] = detail_year
        out["detail_source"] = detail_source
        out["detail_vintage"] = detail_vintage
        out["source"] = source
        out["vintage"] = vintage
        out["notes"] = notes
        frames.append(out[LAUNCH_POPULATION_COLUMNS])

    launch = pd.concat(frames, ignore_index=True)
    launch["population"] = launch["population"].astype("Float64")
    launch["raw_population"] = launch["raw_population"].astype("Float64")
    return launch.sort_values(["geoid", "sex", "age"]).reset_index(drop=True)


def launch_summary(launch: pd.DataFrame) -> pd.DataFrame:
    """One row per county: launch total, status, and where it came from."""
    keys = [c for c in LAUNCH_SUMMARY_COLUMNS if c not in ("population", "raw_total")]
    summary = (
        launch.groupby(keys, dropna=False, sort=False)
        .agg(population=("population", "sum"), raw_total=("raw_population", "sum"))
        .reset_index()
    )
    return summary[LAUNCH_SUMMARY_COLUMNS].sort_values("geoid").reset_index(drop=True)


def check_launch_foots(launch: pd.DataFrame, tolerance: float = 1e-6) -> None:
    """Raise if any county's launch population misses its published total."""
    s = launch_summary(launch)
    miss = (s["population"].astype(float) - s["control_total"].astype(float)).abs()
    bad = s[miss > tolerance]
    if not bad.empty:
        raise AssertionError(
            "launch population does not foot to the published total for:\n"
            f"{bad[['geoid', 'geography', 'population', 'control_total']].to_string(index=False)}"
        )


def component_coverage(
    components: pd.DataFrame,
    launch_year: int,
    *,
    geoids: Iterable[str] | None = None,
    measures: Iterable[str] = DEFAULT_COMPONENT_MEASURES,
) -> pd.DataFrame:
    """Report the latest published year of each component of change.

    One row per (geoid, measure, source) from `county_components.parquet`:
    the latest year that source publishes, the vintage that year comes
    from, `covers_launch_year`, and the published value for the year
    ending at the launch date. A component whose `covers_launch_year` is
    False needs a model estimate.
    """
    c = components[components["measure"].isin(list(measures))]
    if geoids is not None:
        c = c[c["geoid"].isin(list(geoids))]
    c = c[c["value"].notna()]
    keys = ["geoid", "geography", "measure", "source"]
    latest = c.loc[c.groupby(keys, dropna=False)["year"].idxmax(), keys + ["vintage", "year"]]
    latest = latest.rename(columns={"year": "latest_year"})
    at_launch = (
        c[c["year"] == launch_year]
        .sort_values("vintage")
        .drop_duplicates(keys, keep="last")[keys + ["value"]]
        .rename(columns={"value": "launch_value"})
    )
    out = latest.merge(at_launch, on=keys, how="left")
    out["launch_year"] = launch_year
    out["covers_launch_year"] = out["latest_year"] >= launch_year
    return out[COMPONENT_COVERAGE_COLUMNS].sort_values(
        ["geoid", "measure", "source"]
    ).reset_index(drop=True)


def expected_event_indices(
    detail: pd.DataFrame,
    survival: pd.DataFrame,
    *,
    asfr_shape: pd.DataFrame | None = None,
    survival_geoid_for: Callable[[str], str] = lambda geoid: "36000",
    top_code_age: int = 85,
) -> pd.DataFrame:
    """Births and deaths a fixed rate schedule implies for each county-year.

    `births_index` applies one reference fertility schedule to the women
    of each county-year; `deaths_index` applies the survival schedule to
    the whole population. The levels mean little on their own. The ratio
    between two years measures how much the county's age structure alone
    would move births or deaths.

    Returns one row per (geoid, year): `births_index`, `deaths_index`.
    """
    d = detail[detail["sex"].isin(["M", "F"])][["geoid", "year", "sex", "age", "population"]].copy()
    if d.duplicated(["geoid", "year", "sex", "age"]).any():
        raise ValueError(
            "expected_event_indices: detail has more than one row per "
            "(geoid, year, sex, age); pass a single source and vintage"
        )
    d["age"] = d["age"].astype(int).clip(upper=top_code_age)
    d["population"] = d["population"].astype(float)
    d = d.groupby(["geoid", "year", "sex", "age"], as_index=False)["population"].sum()

    shape = reference_asfr_schedule() if asfr_shape is None else asfr_shape
    shape = shape[["age", "asfr_per_1000"]].astype({"age": int, "asfr_per_1000": float})
    women = d[d["sex"] == "F"].merge(shape, on="age", how="inner")
    women["births_index"] = women["population"] * women["asfr_per_1000"] / 1000.0
    births = women.groupby(["geoid", "year"])["births_index"].sum()

    s = survival[survival["sex"].isin(["M", "F"])]
    closed = s[s["band_type"] == "closed"][["geoid", "sex", "age", "Sx"]]
    boundary = s[s["band_type"] == "boundary"][["geoid", "sex", "Sx"]]
    open_ages = pd.DataFrame({"age": [top_code_age - 1, top_code_age]})
    q = pd.concat([closed, boundary.merge(open_ages, how="cross")], ignore_index=True)
    q["q"] = 1.0 - q["Sx"].astype(float)
    q = q.rename(columns={"geoid": "survival_geoid"})[["survival_geoid", "sex", "age", "q"]]

    geoid_map = {g: survival_geoid_for(g) for g in d["geoid"].unique()}
    missing = set(geoid_map.values()) - set(q["survival_geoid"])
    if missing:
        raise ValueError(f"expected_event_indices: no survival rows for {sorted(missing)}")
    d["survival_geoid"] = d["geoid"].map(geoid_map)
    people = d.merge(q, on=["survival_geoid", "sex", "age"], how="left")
    if people["q"].isna().any():
        raise ValueError("expected_event_indices: survival schedule does not cover every age")
    people["deaths_index"] = people["population"] * people["q"]
    deaths = people.groupby(["geoid", "year"])["deaths_index"].sum()

    return pd.concat([births, deaths], axis=1).reset_index()


def _fill_rows(
    geoids: pd.Index,
    geography: pd.Series,
    year: int,
    measure: str,
    values: pd.Series,
    status: str,
    method: pd.Series | str,
    vintage: pd.Series,
    notes: pd.Series,
) -> pd.DataFrame:
    return pd.DataFrame({
        "state_fips": geoids.str[:2],
        "county_fips": geoids.str[2:],
        "geoid": geoids,
        "geography": geography.reindex(geoids).to_numpy(),
        "year": year,
        "measure": measure,
        "value": values.reindex(geoids).to_numpy(dtype=float),
        "value_status": status,
        "method": method if isinstance(method, str) else method.reindex(geoids).to_numpy(),
        "source": "popfc_launch",
        "vintage": vintage.reindex(geoids).to_numpy(),
        "notes": notes.reindex(geoids).to_numpy(),
    })


def build_component_history(
    components: pd.DataFrame,
    totals: pd.DataFrame,
    *,
    launch_year: int | None = None,
    geoids: Iterable[str] | None = None,
    source: str = "census_pep",
    adjust_for_age_structure: bool = False,
    detail: pd.DataFrame | None = None,
    survival: pd.DataFrame | None = None,
    asfr_shape: pd.DataFrame | None = None,
    survival_geoid_for: Callable[[str], str] = lambda geoid: "36000",
    top_code_age: int = 85,
) -> pd.DataFrame:
    """Components of change for every county through the launch year.

    Published `source` rows of `components` pass through as ``observed``
    (latest vintage per county-year-measure). For each later year up to
    `launch_year`, the function fills every measure in
    `COMPONENT_HISTORY_MEASURES`; see the module docstring for the rules.

    `totals` is the reconciled annual county totals. By default births
    and deaths carry the last value forward. With
    `adjust_for_age_structure=True` they are scaled by
    `expected_event_indices`, which needs `detail` (published age × sex
    population, one source and vintage) and `survival` (the engine's
    schedule at `top_code_age`); a county-year whose `detail` lacks
    either of the two years the adjustment needs falls back to carrying
    forward.

    Returns `LAUNCH_COMPONENT_COLUMNS`, one row per (geoid, year, measure).
    """
    c = components[
        (components["source"] == source)
        & components["measure"].isin(COMPONENT_HISTORY_MEASURES)
        & components["value"].notna()
    ]
    if geoids is not None:
        geoids = list(geoids)
        c = c[c["geoid"].isin(geoids)]
    if launch_year is None:
        launch_year = latest_published_total_year(totals, geoids)
    c = c[c["year"] <= launch_year]
    if c.empty:
        raise ValueError(f"build_component_history: no {source!r} components to start from")
    if adjust_for_age_structure and (detail is None or survival is None):
        raise ValueError(
            "build_component_history: adjust_for_age_structure needs `detail` and `survival`"
        )

    keys = ["geoid", "year", "measure"]
    observed = c.sort_values("vintage").drop_duplicates(keys, keep="last").copy()
    observed["value"] = observed["value"].astype(float)
    observed["value_status"] = STATUS_OBSERVED
    observed["method"] = METHOD_PUBLISHED
    observed["notes"] = observed["notes"].fillna("")

    last_year = observed[observed["measure"] == "net_mig"].groupby("geoid")["year"].max()
    fill_years = range(int(last_year.min()) + 1, launch_year + 1)
    if len(fill_years) == 0:
        return _finish_component_history(observed)

    geography = observed.drop_duplicates("geoid").set_index("geoid")["geography"]
    comp_vintage = (
        observed.sort_values("year").drop_duplicates("geoid", keep="last").set_index("geoid")["vintage"]
    )
    t = totals[["geoid", "year", "population"]].astype({"population": float})
    total = t.pivot_table(index="geoid", columns="year", values="population")
    total_vintage = (
        totals.set_index(["geoid", "year"])["vintage"] if "vintage" in totals.columns else None
    )
    idx = None
    if adjust_for_age_structure:
        idx = expected_event_indices(
            detail, survival, asfr_shape=asfr_shape,
            survival_geoid_for=survival_geoid_for, top_code_age=top_code_age,
        ).set_index(["geoid", "year"])

    status = observed.set_index(keys)["value_status"]
    value = observed.set_index(keys)["value"]
    filled: list[pd.DataFrame] = []
    for year in fill_years:
        g = last_year.index[last_year < year]
        for needed in (year - 1, year):
            if needed not in total.columns or total.loc[g, needed].isna().any():
                raise ValueError(
                    f"build_component_history: no published total for {needed}; "
                    f"cannot fill components for {year}"
                )
        pop_change = total.loc[g, year] - total.loc[g, year - 1]
        if total_vintage is not None:
            tv = total_vintage.reindex([(x, year) for x in g]).astype(str)
            tv.index = g
        else:
            tv = pd.Series("unknown", index=g)
        vintage = comp_vintage.reindex(g).astype(str) + "+" + tv

        def prev(measure: str) -> pd.Series:
            out = value.xs((year - 1, measure), level=("year", "measure")).reindex(g)
            if out.isna().any():
                raise ValueError(
                    f"build_component_history: no {measure} for {year - 1} to start from "
                    f"for {list(out.index[out.isna()])}"
                )
            return out

        def prev_status(measure: str) -> pd.Series:
            return status.xs((year - 1, measure), level=("year", "measure")).reindex(g)

        est: dict[str, pd.Series] = {}
        method: dict[str, pd.Series | str] = {}
        notes: dict[str, pd.Series] = {}
        for measure, index_col, people in (
            ("births", "births_index", "the number and ages of women"),
            ("deaths", "deaths_index", "the size and ages of the population"),
        ):
            if idx is None:
                ratio = pd.Series(np.nan, index=g)
            else:
                now = idx[index_col].reindex([(x, year - 1) for x in g]).to_numpy()
                before = idx[index_col].reindex([(x, year - 2) for x in g]).to_numpy()
                ratio = pd.Series(now / before, index=g)
            adjusted = ratio.notna()
            ratio = ratio.where(adjusted, 1.0)
            last = prev(measure)
            est[measure] = last * ratio
            method[measure] = pd.Series(
                np.where(adjusted, METHOD_AGE_ADJUSTED, METHOD_CARRIED), index=g
            )
            start = (
                f"No published {measure} for the year ending 7/1/{year}. We started from the "
                f"{year - 1} value (" + last.map("{:,.0f}".format) + "; " + prev_status(measure) + ")"
            )
            notes[measure] = pd.Series(
                np.where(
                    adjusted,
                    start + " and multiplied it by " + ratio.map("{:.4f}".format)
                    + f", the change from {year - 2} to {year - 1} in the {measure} that fixed "
                    f"rates imply for {people}.",
                    start + " and carried it forward unchanged.",
                ),
                index=g,
            )

        est["natural_change"] = est["births"] - est["deaths"]
        method["natural_change"] = METHOD_BIRTHS_MINUS_DEATHS
        notes["natural_change"] = pd.Series("Estimated births minus estimated deaths.", index=g)

        est["pop_change"] = pop_change
        method["pop_change"] = METHOD_TOTAL_DIFFERENCE
        notes["pop_change"] = (
            f"Published {year} total (" + total.loc[g, year].map("{:,.0f}".format)
            + f") minus published {year - 1} total ("
            + total.loc[g, year - 1].map("{:,.0f}".format) + ")."
        )

        est["residual"] = pd.Series(0.0, index=g)
        method["residual"] = METHOD_ASSUMED_ZERO
        notes["residual"] = pd.Series(
            "The Census Bureau publishes a small residual; we cannot estimate it and set it to zero.",
            index=g,
        )

        est["net_mig"] = pop_change - est["natural_change"]
        method["net_mig"] = METHOD_NET_RESIDUAL
        notes["net_mig"] = pd.Series(
            "Change in the published total minus estimated natural change, so births, "
            "deaths, and net migration add up to the published population change.",
            index=g,
        )

        last_int = prev("international_mig")
        est["international_mig"] = last_int
        method["international_mig"] = METHOD_CARRIED
        notes["international_mig"] = (
            f"No published international migration for the year ending 7/1/{year}. We carried "
            f"the {year - 1} value (" + last_int.map("{:,.0f}".format) + "; "
            + prev_status("international_mig")
            + ") forward unchanged. Weak estimate: county international migration can move "
            "by as much as its own level from one year to the next."
        )

        est["domestic_mig"] = est["net_mig"] - est["international_mig"]
        method["domestic_mig"] = METHOD_NET_MINUS_INTERNATIONAL
        notes["domestic_mig"] = pd.Series(
            "Estimated net migration minus international migration carried forward. "
            "Only as good as the international figure.",
            index=g,
        )

        for measure in COMPONENT_HISTORY_MEASURES:
            row_status = STATUS_CONTROLLED if measure == "pop_change" else STATUS_ESTIMATED
            filled.append(_fill_rows(
                g, geography, year, measure, est[measure], row_status,
                method[measure], vintage, notes[measure],
            ))
            new_index = pd.MultiIndex.from_arrays(
                [g, [year] * len(g), [measure] * len(g)], names=keys
            )
            value = pd.concat([value, pd.Series(est[measure].to_numpy(), index=new_index)])
            status = pd.concat([status, pd.Series(row_status, index=new_index)])

    return _finish_component_history(pd.concat([observed, *filled], ignore_index=True))


def _finish_component_history(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[LAUNCH_COMPONENT_COLUMNS].copy()
    out["year"] = out["year"].astype(int)
    out["value"] = out["value"].astype("Float64")
    return out.sort_values(["geoid", "year", "measure"]).reset_index(drop=True)


def check_component_identities(history: pd.DataFrame, tolerance: float = 0.5) -> None:
    """Raise if a county-year's components of change do not add up.

    Checks, wherever every term is present: natural change = births −
    deaths; net migration = domestic + international; population change =
    natural change + net migration + residual.
    """
    w = history.pivot_table(index=["geoid", "year"], columns="measure", values="value").astype(float)
    checks = {
        "natural_change = births - deaths": w["natural_change"] - (w["births"] - w["deaths"]),
        "net_mig = domestic_mig + international_mig":
            w["net_mig"] - (w["domestic_mig"] + w["international_mig"]),
        "pop_change = natural_change + net_mig + residual":
            w["pop_change"] - (w["natural_change"] + w["net_mig"] + w["residual"]),
    }
    for name, gap in checks.items():
        bad = gap[gap.abs() > tolerance]
        if not bad.empty:
            raise AssertionError(
                f"components of change do not add up ({name}) for:\n{bad.head(10).to_string()}"
            )
