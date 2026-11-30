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
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

from popfc.models.cohort_component import project_one_county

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
) -> Ager:
    """Build an ager that advances one county one year with the forecast engine.

    The ager uses the same survival and net-migration rates as the
    forecast and the latest county ASFR schedule dated on or before the
    year it ages from.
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
            top_code_age=top_code_age,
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
