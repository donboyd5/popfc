"""Launch-year population for the town forecast, with provenance.

## The rule

Towns launch from the same year as their county: the latest year with a
published total. The Census Bureau publishes a total for every town
every year, but no age × sex detail; the only detail is the ACS 5-year
file, centered two years before its last year. So a town's launch
population is always ours, and it is built to agree with everything
that *is* published:

1. Start from the town's ACS age × sex structure at its center year.
2. Move it toward the town model's next projection by the share of the
   projection step that separates the center year from the launch year
   (three fifths, for a 2022 structure and a 2025 launch).
3. Adjust all towns together (iterative proportional fitting) so that
   each town sums to its published launch-year total and the towns sum
   to the county's launch-year population in every sex × age band.

Every value is ``estimated`` when step 2 applies and ``controlled`` when
the detail is already at the launch year. Each row records the value
before step 3, the published town total, and the sources.

## Special populations

State prisoners (`popfc.special_pop`) do not age in place and their
number is known, by age and sex, for the launch year. When `special` is
given, steps 1 to 3 run on the population without them: the caller
passes detail and projections that already exclude prisoners, the
builder takes the prisoners out of the published totals before fitting,
and adds them back afterwards. `special_population` records the part of
each value that is prisoners.
"""

from __future__ import annotations

import pandas as pd

from popfc.constrain.ipf import apply_ipf_constraint
from popfc.launch import STATUS_CONTROLLED, STATUS_ESTIMATED

TOWN_LAUNCH_COLUMNS: list[str] = [
    "geoid",
    "geography",
    "year",             # launch year (July 1)
    "sex",              # "F" | "M"
    "age_band_start",
    "age_band_end",
    "population",       # Float64 — the value the forecast launches from
    "value_status",     # "controlled" | "estimated"
    "method",
    "raw_population",   # Float64 — value before fitting to the published totals
    "special_population",  # part of population and raw_population that is state prisoners
    "control_total",    # published town total the detail sums to
    "control_source",
    "control_vintage",
    "detail_year",      # center year of the ACS structure we started from
    "detail_source",
    "detail_vintage",
    "source",
    "vintage",
    "notes",
]

TOWN_LAUNCH_SUMMARY_COLUMNS: list[str] = [
    "geoid",
    "geography",
    "year",
    "population",
    "value_status",
    "method",
    "raw_total",
    "special_total",    # state prisoners included in population, raw_total, and control_total
    "control_total",
    "control_factor",   # (control_total − special_total) / (raw_total − special_total)
    "control_source",
    "control_vintage",
    "detail_year",
    "detail_source",
    "detail_vintage",
    "notes",
]

CELL = ["geoid", "sex", "age_band_start"]


def build_town_launch_population(
    detail: pd.DataFrame,
    town_totals: pd.DataFrame,
    parent_agesex: pd.DataFrame,
    *,
    detail_year: int,
    launch_year: int,
    detail_source: str,
    detail_vintage: str,
    parent_label: str,
    projected: pd.DataFrame | None = None,
    step_years: int = 5,
    age_forward: bool = True,
    caution_threshold: float = 0.10,
    special: pd.DataFrame | None = None,
    special_label: str = "state prisoners (NYS DOCCS count for March 31)",
) -> pd.DataFrame:
    """Build the launch-year age × sex population for a county's towns.

    Parameters
    ----------
    detail
        Town population by sex and 5-year band at `detail_year`: `geoid`,
        `geography`, `sex`, `age_band_start`, `age_band_end`, `population`.
    town_totals
        Published town totals: `geoid`, `year`, `population`, `source`,
        `vintage`. Must cover `launch_year` for every town in `detail`.
    parent_agesex
        The county's launch-year population by `sex` and `age_band_start`.
        Its total must equal the sum of the published town totals.
    parent_label
        How to describe `parent_agesex` in the notes, for example
        "Washington County's observed 2025 age × sex population".
    projected
        The town model's projection of `detail` one step
        (`detail_year + step_years`) ahead, same columns. Required when
        `launch_year > detail_year` and `age_forward` is True.
    age_forward
        False keeps the `detail_year` structure and only fits it to the
        published totals. The audit uses it as the benchmark.
    caution_threshold
        A town whose published total differs from its pre-fit total by
        more than this share gets a caution in `notes`: something changed
        that the town model did not anticipate (a prison closing, for
        example), and a level change that large rarely falls evenly
        across ages.
    special
        Launch-year special population of the towns: `geoid`, `sex`,
        `age_band_start`, `population`. When given, `detail` and
        `projected` must already exclude it; `town_totals` and
        `parent_agesex` must include it. It must cover the county's whole
        special population, because the builder subtracts its sum from
        `parent_agesex`.

    Returns `TOWN_LAUNCH_COLUMNS`, one row per (town, sex, age band).
    """
    gap = launch_year - detail_year
    if not 0 <= gap <= step_years:
        raise ValueError(
            f"build_town_launch_population: launch year {launch_year} must fall within one "
            f"{step_years}-year step of the detail year {detail_year}"
        )
    base = detail[["geoid", "geography", "sex", "age_band_start", "age_band_end", "population"]].copy()
    base["population"] = base["population"].astype(float)
    if base.duplicated(CELL).any():
        raise ValueError("build_town_launch_population: detail has duplicate cells")

    aged = age_forward and gap > 0
    if aged:
        if projected is None:
            raise ValueError(
                "build_town_launch_population: detail stops before the launch year; "
                "pass the town model's next projection as `projected`"
            )
        nxt = projected[CELL + ["population"]].rename(columns={"population": "next"})
        base = base.merge(nxt, on=CELL, how="left", validate="one_to_one")
        if base["next"].isna().any():
            raise ValueError("build_town_launch_population: `projected` does not cover every cell")
        weight = gap / step_years
        base["raw_population"] = base["population"] + weight * (
            base["next"].astype(float) - base["population"]
        )
    else:
        base["raw_population"] = base["population"]

    controls = town_totals[town_totals["year"] == launch_year]
    controls = controls[controls["geoid"].isin(base["geoid"].unique())]
    missing = set(base["geoid"]) - set(controls["geoid"])
    if missing:
        raise ValueError(
            f"build_town_launch_population: no published {launch_year} total for {sorted(missing)}"
        )
    if controls["geoid"].duplicated().any():
        raise ValueError("build_town_launch_population: more than one total per town")
    rows = controls[["geoid", "population"]].astype({"population": float})
    cols = parent_agesex[["sex", "age_band_start", "population"]].astype({"population": float})
    if abs(rows["population"].sum() - cols["population"].sum()) > 0.5:
        raise ValueError(
            "build_town_launch_population: published town totals sum to "
            f"{rows['population'].sum():,.1f} but the county age × sex population sums to "
            f"{cols['population'].sum():,.1f}"
        )

    if special is None:
        base["special_population"] = 0.0
    else:
        sp = special.groupby(CELL, as_index=False)["population"].sum().rename(
            columns={"population": "special_population"})
        stray = set(sp["geoid"]) - set(base["geoid"])
        if stray:
            raise ValueError(
                f"build_town_launch_population: special population for towns not in detail: {sorted(stray)}"
            )
        base = base.merge(sp, on=CELL, how="left", validate="one_to_one")
        base["special_population"] = base["special_population"].fillna(0.0)
        if abs(base["special_population"].sum() - sp["special_population"].sum()) > 1e-6:
            raise ValueError("build_town_launch_population: special population has cells not in detail")
        rows = rows.assign(
            population=rows["population"]
            - rows["geoid"].map(base.groupby("geoid")["special_population"].sum())
        )
        by_cell = base.groupby(["sex", "age_band_start"])["special_population"].sum()
        cols = cols.assign(
            population=cols["population"]
            - pd.MultiIndex.from_frame(cols[["sex", "age_band_start"]]).map(by_cell).to_numpy()
        )
        if (rows["population"] < 0).any() or (cols["population"] < 0).any():
            raise ValueError(
                "build_town_launch_population: special population exceeds a published total"
            )

    seed = base[CELL + ["raw_population"]].rename(columns={"raw_population": "population"})
    fit = apply_ipf_constraint(seed, column_targets=cols, row_targets=rows, tol=1e-9, max_iter=1000)
    if not fit.converged:
        raise RuntimeError(
            "build_town_launch_population: fitting to the published totals did not converge "
            f"(largest change {fit.max_abs_change:.3g} after {fit.iterations} iterations)"
        )
    out = base.merge(
        fit.adjusted[CELL + ["population"]].rename(columns={"population": "fitted"}),
        on=CELL, validate="one_to_one",
    )
    special_total = out.groupby("geoid")["special_population"].transform("sum")
    raw_total = out.groupby("geoid")["raw_population"].transform("sum") + special_total
    out["population"] = out["fitted"] + out["special_population"]
    out["raw_population"] = out["raw_population"] + out["special_population"]

    meta = controls.set_index("geoid")
    out["control_total"] = out["geoid"].map(meta["population"].astype(float))
    out["control_source"] = out["geoid"].map(meta["source"])
    out["control_vintage"] = out["geoid"].map(meta["vintage"])

    if aged:
        status = STATUS_ESTIMATED
        method = f"acs_structure_aged_{gap}yr_fitted_to_town_total_and_county_agesex"
        moved = (
            f", moved it {gap} of {step_years} years toward the town model's "
            f"{detail_year + step_years} projection"
        )
    else:
        status = STATUS_ESTIMATED if gap > 0 else STATUS_CONTROLLED
        method = "acs_structure_fitted_to_town_total_and_county_agesex"
        moved = ""
    out["notes"] = (
        f"The Census Bureau publishes no age × sex detail for towns for {launch_year}. We started "
        f"from the {detail_source} {detail_vintage} age × sex structure, centered on "
        f"{detail_year}{moved} (total " + raw_total.map("{:,.0f}".format)
        + "), then adjusted all towns together so this town sums to its published "
        f"{launch_year} total (" + out["control_total"].map("{:,.0f}".format) + "; "
        + out["control_source"].astype(str) + " " + out["control_vintage"].astype(str)
        + f") and the towns sum to {parent_label} in every sex × age band."
    )
    out["notes"] = out["notes"].where(
        special_total == 0,
        out["notes"] + " Of the published total, " + special_total.map("{:,.0f}".format)
        + f" are {special_label}; we held them out of the steps above and added them back "
        "by age and sex.",
    )
    level_gap = (out["control_total"] - special_total) / (raw_total - special_total) - 1.0
    out["notes"] = out["notes"].where(
        level_gap.abs() <= caution_threshold,
        out["notes"] + " Caution: the published total is "
        + (100 * level_gap).map("{:+.0f}%".format)
        + " from the pre-fit total"
        + pd.Series(" (both without the special population)", index=out.index).where(
            special_total > 0, "")
        + ", so this town's age × sex split is less reliable.",
    )
    out["year"] = launch_year
    out["value_status"] = status
    out["method"] = method
    out["detail_year"] = detail_year
    out["detail_source"] = detail_source
    out["detail_vintage"] = detail_vintage
    out["source"] = "popfc_launch"
    out["vintage"] = detail_vintage + "+" + out["control_vintage"].astype(str)
    out["population"] = out["population"].astype("Float64")
    out["raw_population"] = out["raw_population"].astype("Float64")
    out["special_population"] = out["special_population"].astype("Float64")
    return out[TOWN_LAUNCH_COLUMNS].sort_values(CELL).reset_index(drop=True)


def town_launch_summary(launch: pd.DataFrame) -> pd.DataFrame:
    """One row per town: launch total, status, and where it came from."""
    keys = [
        c for c in TOWN_LAUNCH_SUMMARY_COLUMNS
        if c not in ("population", "raw_total", "special_total", "control_factor")
    ]
    summary = (
        launch.groupby(keys, dropna=False, sort=False)
        .agg(population=("population", "sum"), raw_total=("raw_population", "sum"),
             special_total=("special_population", "sum"))
        .reset_index()
    )
    summary["control_factor"] = (summary["control_total"] - summary["special_total"]) / (
        summary["raw_total"].astype(float) - summary["special_total"]
    )
    return summary[TOWN_LAUNCH_SUMMARY_COLUMNS].sort_values("geoid").reset_index(drop=True)


def check_town_launch_foots(
    launch: pd.DataFrame, parent_agesex: pd.DataFrame, tolerance: float = 1e-4
) -> None:
    """Raise unless the launch matches both sets of published totals.

    Every town must sum to its `control_total`, and the towns must sum to
    `parent_agesex` in every (sex, age band).
    """
    towns = launch.groupby("geoid").agg(
        population=("population", "sum"), control_total=("control_total", "first")
    )
    miss = (towns["population"].astype(float) - towns["control_total"]).abs()
    if (miss > tolerance).any():
        raise AssertionError(
            "town launch does not sum to the published town total for:\n"
            f"{towns[miss > tolerance].to_string()}"
        )
    cells = launch.groupby(["sex", "age_band_start"])["population"].sum().astype(float)
    target = parent_agesex.set_index(["sex", "age_band_start"])["population"].astype(float)
    gap = (cells - target.reindex(cells.index)).abs()
    if gap.isna().any() or (gap > tolerance).any():
        raise AssertionError(
            "town launch does not sum to the county age × sex population for:\n"
            f"{gap[gap.isna() | (gap > tolerance)].to_string()}"
        )
