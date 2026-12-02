"""Net international migration as an explicit count, kept out of the
migration rates.

The residual method measures one net migration rate per sex and age and
the forecast repeats it every year. That treats international migration,
which national policy can move by a factor of several within a year or two,
the same as domestic migration. This module separates the two:

- **History.** `build_international_history` assembles each county's net
  international migration per year (years ending July 1) from the Census
  Bureau's components of change, one vintage per stretch of years, plus the
  US total. `international_by_age` spreads each year's count across sex and
  age so `popfc.models.migration.build_windowed_migration_rates` can remove
  it before measuring rates.
- **Forecast.** `national_nim_path` states the national level year by year,
  `international_share` gives each county's share of the national total,
  and `international_from_national` multiplies them. The engine adds the
  resulting people each year (`project_one_county(..., international=...)`).

The county figures are the Census Bureau's allocation of a national
estimate, not counts, and carry no age detail. The age and sex pattern is
national (`popfc.data.census_projections`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

US_GEOID = "US"
US_NAME = "United States"
STATE_COUNTY_FIPS = "000"

INTERNATIONAL_HISTORY_COLUMNS: list[str] = [
    "geoid", "geography", "year", "international_mig",
    "value_status",   # "observed" | "estimated"
    "method", "source", "vintage", "notes",
]
INTERNATIONAL_BY_AGE_COLUMNS: list[str] = ["geoid", "year", "sex", "age", "migrants"]
AGE_PATTERN_COLUMNS: list[str] = ["sex", "age", "share", "source", "vintage", "notes"]
INTERNATIONAL_SHARE_COLUMNS: list[str] = [
    "geoid", "geography", "share", "county_sum", "national_sum", "share_years",
]


def build_international_history(
    components: pd.DataFrame,
    *,
    stub_weight_prior_year: float = 0.75,
) -> pd.DataFrame:
    """Net international migration per geography and year ending July 1.

    `components` holds `international_mig` rows (`COMPONENTS_LONG_COLUMNS`)
    from several Census vintages. It must include every state row
    (`county_fips == "000"`) so the US total can be summed, plus whatever
    counties the caller wants.

    The first year of each vintage covers April 1 to July 1 only, so it is
    not a full year. For each year the function uses the latest vintage
    that covers the full year (`observed`). A year no vintage covers in
    full (2010: Vintage 2009 stops at July 2009, Vintage 2020 starts at
    April 2010) is `estimated` as the published April-June value plus
    `stub_weight_prior_year` of the year before.

    Returns `INTERNATIONAL_HISTORY_COLUMNS`, including a `US_GEOID` row per
    year.
    """
    d = components[components["measure"] == "international_mig"].copy()
    if d.empty:
        raise ValueError("build_international_history: no international_mig rows")
    d["value"] = d["value"].astype(float)
    states = d[d["county_fips"] == STATE_COUNTY_FIPS]
    n_states = states.groupby(["vintage", "year"])["geoid"].nunique()
    if n_states.nunique() != 1 or int(n_states.iloc[0]) < 50:
        raise ValueError(
            "build_international_history: need every state row in every vintage to sum the US total"
        )
    us = states.groupby(["vintage", "year", "source"], as_index=False)["value"].sum()
    us["geoid"] = US_GEOID
    us["geography"] = US_NAME
    d = pd.concat([d[["geoid", "geography", "year", "value", "source", "vintage"]], us],
                  ignore_index=True)

    first = d.groupby("vintage")["year"].transform("min")
    full = d[d["year"] > first]
    stub = d[d["year"] == first]
    full = full.sort_values("vintage").drop_duplicates(["geoid", "year"], keep="last").copy()
    full["value_status"] = "observed"
    full["method"] = "published"
    full["notes"] = ""

    lo, hi = int(full["year"].min()), int(full["year"].max())
    have = set(int(y) for y in full["year"].unique())
    filled = []
    for year in sorted(set(range(lo, hi + 1)) - have):
        s = stub[stub["year"] == year].sort_values("vintage").drop_duplicates("geoid", keep="last")
        prior = full[full["year"] == year - 1].set_index("geoid")
        if s.empty or prior.empty:
            raise ValueError(f"build_international_history: no data to estimate {year}")
        s = s[s["geoid"].isin(prior.index)].copy()
        prior_value = prior["value"].reindex(s["geoid"]).to_numpy()
        prior_vintage = prior["vintage"].reindex(s["geoid"]).to_numpy()
        s["notes"] = (
            "April-June " + s["value"].map("{:,.0f}".format) + " published; plus "
            + f"{stub_weight_prior_year:.2f} x " + pd.Series(prior_value, index=s.index).map("{:,.0f}".format)
            + f" (the {year - 1} value) for July-March"
        )
        s["value"] = s["value"].to_numpy() + stub_weight_prior_year * prior_value
        s["vintage"] = s["vintage"].astype(str) + "+" + pd.Series(prior_vintage, index=s.index).astype(str)
        s["value_status"] = "estimated"
        s["method"] = "published April-June value plus a share of the prior year"
        filled.append(s)

    out = pd.concat([full, *filled], ignore_index=True)
    names = out.dropna(subset=["geography"]).sort_values("year").groupby("geoid")["geography"].last()
    out["geography"] = out["geoid"].map(names)
    out = out.rename(columns={"value": "international_mig"})
    out["year"] = out["year"].astype(int)
    return out[INTERNATIONAL_HISTORY_COLUMNS].sort_values(["geoid", "year"]).reset_index(drop=True)


def international_age_pattern(
    nim_projection: pd.DataFrame,
    *,
    years: tuple[int, int],
    top_code_age: int = 85,
) -> pd.DataFrame:
    """Share of net international migrants in each sex and age.

    `nim_projection` is `popfc.data.census_projections.NIM_PROJECTION_COLUMNS`.
    Shares are summed migrants over `years` (inclusive) divided by the total,
    so they sum to 1. A share can be negative: at some older ages more
    people leave the country than arrive.
    """
    d = nim_projection[nim_projection["year"].between(*years)]
    if d.empty:
        raise ValueError(f"international_age_pattern: no projection rows for {years}")
    if int(d["age"].max()) != top_code_age:
        raise ValueError(
            f"international_age_pattern: projection top code {int(d['age'].max())} != {top_code_age}"
        )
    by = d.groupby(["sex", "age"], as_index=False)["net_international_migration"].sum()
    total = float(by["net_international_migration"].sum())
    if total <= 0:
        raise ValueError("international_age_pattern: projected net migration is not positive")
    by["share"] = by["net_international_migration"].astype(float) / total
    by["source"] = str(d["source"].iloc[0])
    by["vintage"] = str(d["vintage"].iloc[0])
    by["notes"] = f"national pattern, projection years {years[0]}-{years[1]}"
    return by[AGE_PATTERN_COLUMNS].sort_values(["sex", "age"]).reset_index(drop=True)


def international_by_age(totals: pd.DataFrame, pattern: pd.DataFrame) -> pd.DataFrame:
    """Spread yearly totals (`geoid`, `year`, `international_mig`) across sex
    and age with `pattern`. Returns `INTERNATIONAL_BY_AGE_COLUMNS`; ages are
    ages at the end of the year."""
    share_sum = float(pattern["share"].sum())
    if abs(share_sum - 1.0) > 1e-9:
        raise ValueError(f"international_by_age: pattern shares sum to {share_sum}, not 1")
    t = totals[["geoid", "year", "international_mig"]].copy()
    out = t.merge(pattern[["sex", "age", "share"]], how="cross")
    out["migrants"] = out["international_mig"].astype(float) * out["share"].astype(float)
    out["year"] = out["year"].astype(int)
    out["age"] = out["age"].astype(int)
    return out[INTERNATIONAL_BY_AGE_COLUMNS].sort_values(
        ["geoid", "year", "sex", "age"]).reset_index(drop=True)


def international_share(
    history: pd.DataFrame,
    *,
    years: tuple[int, int],
    national_geoid: str = US_GEOID,
) -> pd.DataFrame:
    """Each geography's share of national net international migration:
    its sum over `years` (inclusive) divided by the national sum."""
    d = history[history["year"].between(*years)]
    expected = years[1] - years[0] + 1
    n_years = d.groupby("geoid")["year"].nunique()
    short = sorted(n_years[n_years != expected].index)
    if short:
        raise ValueError(f"international_share: {short[:5]} lack some of the years {years}")
    sums = d.groupby("geoid").agg(
        geography=("geography", "last"), county_sum=("international_mig", "sum")).reset_index()
    national = float(sums.loc[sums["geoid"] == national_geoid, "county_sum"].iloc[0])
    if national <= 0:
        raise ValueError("international_share: national sum is not positive")
    sums["national_sum"] = national
    sums["share"] = sums["county_sum"].astype(float) / national
    sums["share_years"] = f"{years[0]}-{years[1]}"
    return sums[INTERNATIONAL_SHARE_COLUMNS]


def national_nim_path(
    first_year: int,
    last_year: int,
    *,
    hold_level: float,
    hold_through: int,
    long_run: pd.Series | float,
    return_by: int | None = None,
) -> pd.Series:
    """National net international migration per forecast year.

    The level is `hold_level` through `hold_through`. After that it moves in
    a straight line to the long-run level, reaching it in `return_by`, and
    follows the long-run level from then on. `long_run` is a number or a
    Series indexed by year. With `return_by=None` the level stays at
    `hold_level` to `last_year`.
    """
    years = np.arange(first_year, last_year + 1)

    def lr(y: int) -> float:
        return float(long_run.loc[y]) if isinstance(long_run, pd.Series) else float(long_run)

    if return_by is not None and return_by <= hold_through:
        raise ValueError("national_nim_path: return_by must be after hold_through")
    values = []
    for y in years:
        if return_by is None or y <= hold_through:
            values.append(float(hold_level))
        elif y >= return_by:
            values.append(lr(int(y)))
        else:
            w = (y - hold_through) / (return_by - hold_through)
            values.append(float(hold_level) + w * (lr(return_by) - float(hold_level)))
    return pd.Series(values, index=pd.Index(years, name="year"), name="national_nim")


def international_from_national(shares: pd.DataFrame, national: pd.Series) -> pd.DataFrame:
    """County totals per year: national level times the county's share.
    Returns `geoid`, `geography`, `year`, `international_mig`."""
    nat = national.rename("national_nim").reset_index()
    nat.columns = ["year", "national_nim"]
    out = shares[["geoid", "geography", "share"]].merge(nat, how="cross")
    out["international_mig"] = out["share"].astype(float) * out["national_nim"].astype(float)
    return out[["geoid", "geography", "year", "international_mig"]]
