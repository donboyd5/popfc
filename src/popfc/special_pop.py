"""Special populations: people who live in a place but do not move, age,
or have children there the way residents do.

The Census Bureau counts state prisoners where they are held. A prison
that shrinks or closes lowers the county's population, and a
residual-method migration rate reads the loss as out-migration that will
recur every year. Standard practice in sub-state projections is to:

1. subtract the special population from the population by age and sex,
2. measure migration and run the projection on the rest (the
   *household population*, in this module's shorthand), and
3. add the special population back at its launch-year level, with a
   fixed age × sex mix, in every forecast year.

The special population here is the state prison population from
`popfc.data.nysdoccs`. Nursing homes stay in the household population on
purpose: their residents come from, and die out of, the local
population, which is what survival rates already describe.

Timing: the prison counts are for March 31 and the population estimates
for July 1 of the same year. The Census Bureau's own timing of a prison
drawdown can differ from the prison counts by a year, so adjusted
migration for a single year is noisier than a multi-year average.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

SPECIAL_BY_AGE_COLUMNS: list[str] = ["geoid", "year", "sex", "age", "population"]
SPECIAL_BY_BAND_COLUMNS: list[str] = ["geoid", "year", "sex", "age_band_start", "population"]

ADJUSTED_MIGRATION_MEASURES: tuple[str, ...] = ("net_mig", "domestic_mig", "pop_change")


def special_population_by_age(
    custody: pd.DataFrame, *, geo_col: str = "geoid", top_code_age: int = 85
) -> pd.DataFrame:
    """Sum facility-level counts to (geography, year, sex, single year of age).

    `geo_col="geoid"` gives counties; `geo_col="mcd_geoid"` gives towns and
    drops facilities with no town on file. Ages above `top_code_age` join
    the open band.
    """
    d = custody.dropna(subset=[geo_col])
    out = (
        d.assign(
            geoid=d[geo_col].astype(str),
            age=np.minimum(d["age"].astype(int), top_code_age),
            population=d["population"].astype(float),
        )
        .groupby(["geoid", "year", "sex", "age"], as_index=False)["population"].sum()
    )
    out["year"] = out["year"].astype(int)
    return out[SPECIAL_BY_AGE_COLUMNS]


def special_population_by_band(special_by_age: pd.DataFrame) -> pd.DataFrame:
    """Sum single years of age to 5-year bands (85+ open)."""
    d = special_by_age.assign(
        age_band_start=np.minimum(special_by_age["age"].astype(int) // 5 * 5, 85)
    )
    out = d.groupby(["geoid", "year", "sex", "age_band_start"], as_index=False)["population"].sum()
    return out[SPECIAL_BY_BAND_COLUMNS]


def special_population_totals(special: pd.DataFrame) -> pd.DataFrame:
    """Total special population per (geoid, year)."""
    return special.groupby(["geoid", "year"], as_index=False)["population"].sum()


def hold_special_population_outside_range(
    special: pd.DataFrame, years: range | list[int]
) -> pd.DataFrame:
    """Extend a special population to `years` it does not cover.

    Years before a geography's first count repeat the first count; years
    after its last repeat the last. Use when a history reaches back before
    the special-population data begin: the level is then assumed flat, so
    its true changes in those years stay in measured migration.
    """
    keys = ["geoid", "sex", "age"]
    have = sorted(int(y) for y in special["year"].unique())
    first, last = have[0], have[-1]
    frames = [special]
    for y in years:
        if y < first:
            frames.append(special[special["year"] == first].assign(year=int(y)))
        elif y > last:
            frames.append(special[special["year"] == last].assign(year=int(y)))
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["geoid", "year", "sex", "age"]).reset_index(drop=True)[
        [c for c in special.columns if c in (*keys, "year", "population")]
    ]


def subtract_special_population(
    pop: pd.DataFrame,
    special: pd.DataFrame,
    *,
    keys: tuple[str, ...] = ("geoid", "year", "sex", "age"),
    label: str = "subtract_special_population",
) -> pd.DataFrame:
    """Return `pop` with the special population removed from `population`.

    Rows of `pop` with no match in `special` pass through unchanged. A
    cell where the special population exceeds the total is set to zero,
    and the shortfall is taken from the other cells of the same
    (geography, year, sex) in proportion to their size, so every
    (geography, year, sex) total comes out right. The function warns with
    the number of people moved this way.
    """
    keys = list(keys)
    group = [k for k in keys if k not in ("age", "age_band_start")]
    s = special.groupby(keys, as_index=False)["population"].sum().rename(
        columns={"population": "_special"}
    )
    out = pop.merge(s, on=keys, how="left", validate="many_to_one")
    out["_special"] = out["_special"].fillna(0.0)
    found = s[s["_special"] > 0].merge(
        pop[keys].drop_duplicates(), on=keys, how="left", indicator=True
    )
    unmatched = found.loc[found["_merge"] == "left_only", "_special"]
    total = out["population"].astype(float)
    household = total - out["_special"]

    shortfall = (-household).clip(lower=0.0)
    if (shortfall > 0).any():
        household = household.clip(lower=0.0)
        group_short = shortfall.groupby([out[g] for g in group]).transform("sum")
        group_hh = household.groupby([out[g] for g in group]).transform("sum")
        if (group_short > group_hh).any():
            raise ValueError(f"{label}: special population exceeds the total population")
        household = household * (1.0 - group_short / group_hh.where(group_hh > 0, 1.0))
        warnings.warn(
            f"{label}: special population exceeded the total in {int((shortfall > 0).sum())} "
            f"cells; moved {shortfall.sum():,.0f} people to other ages of the same sex",
            stacklevel=2,
        )
    if len(unmatched):
        warnings.warn(
            f"{label}: {len(unmatched)} special-population cells ({unmatched.sum():,.0f} people) "
            "had no matching population row and were not subtracted",
            stacklevel=2,
        )
    out["population"] = household.astype("Float64")
    return out.drop(columns="_special")


def add_special_population(
    pop: pd.DataFrame,
    special_at_launch: pd.DataFrame,
    *,
    keys: tuple[str, ...] = ("geoid", "sex", "age"),
) -> pd.DataFrame:
    """Add a fixed special population to every row of `pop` that matches `keys`.

    `special_at_launch` holds one launch-year population per key; it is
    added to every year and scenario in `pop`.
    """
    keys = list(keys)
    s = special_at_launch.groupby(keys, as_index=False)["population"].sum().rename(
        columns={"population": "_special"}
    )
    out = pop.merge(s, on=keys, how="left", validate="many_to_one")
    out["population"] = (
        out["population"].astype(float) + out["_special"].fillna(0.0)
    ).astype("Float64")
    return out.drop(columns="_special")


def adjust_components_for_special_population(
    components: pd.DataFrame,
    special_totals: pd.DataFrame,
    *,
    measures: tuple[str, ...] = ADJUSTED_MIGRATION_MEASURES,
    skip_years: tuple[int, ...] = (),
) -> pd.DataFrame:
    """Remove the change in the special population from migration components.

    For each county and year, `value − (special[year] − special[year − 1])`
    replaces `value` for every measure in `measures`. A prison that loses
    500 people shows up in the published estimates as 500 net domestic
    out-migrants; after the adjustment those 500 are gone from `net_mig`,
    `domestic_mig`, and `pop_change`, which then describe the household
    population.

    `skip_years` lists component years that do not span a full year (the
    April-to-July 2020 stub) and are left alone.
    """
    wide = special_totals.pivot(index="year", columns="geoid", values="population").sort_index()
    wide = wide.reindex(range(int(wide.index.min()), int(wide.index.max()) + 1)).fillna(0.0)
    change = wide.diff().stack().rename("_change").reset_index()
    change = change[~change["year"].isin(skip_years)]

    out = components.merge(change, on=["geoid", "year"], how="left", validate="many_to_one")
    hit = out["measure"].isin(measures) & out["_change"].notna() & (out["_change"] != 0)
    values = out["value"].astype("Float64")
    out["value"] = values.where(~hit, values - out["_change"])
    if "notes" in out.columns:
        out["notes"] = out["notes"].fillna("").where(
            ~hit,
            out["notes"].fillna("").str.cat(
                "; household basis: removed special-population change of "
                + out["_change"].map("{:+,.0f}".format),
            ).str.lstrip("; "),
        )
    return out.drop(columns="_change")
