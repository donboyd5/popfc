"""Generator for notebooks/13_launch_fill_audit.ipynb.

Run from project root (with venv active):
    python notebooks/_build_13_launch_fill_audit.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOK_PATH = Path(__file__).parent / "13_launch_fill_audit.ipynb"


def md(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip("\n"))


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip("\n"))


CELLS = [
    md("""
# 13 — Launch fill-in audit: how good are `estimated` launch values?

**Why this notebook exists.** The forecast launches from the latest year
with a published county total (`popfc.launch`). Each spring the Census
Bureau posts new county totals about three months before the matching
age × sex detail. In that window the launch builder ages the previous
vintage's detail forward one year with the cohort-component engine and
scales it to the new published total, labeling every value `estimated`.

**The test.** We can check that fill-in against real data. We pretend it
is spring 2026: we have the **Vintage 2025 county totals for 7/1/2025**
but only the **Vintage 2024 age × sex detail (through 7/1/2024)**. We
build the 2025 launch population the way the builder would have, then
compare it, cell by cell, with the Vintage 2025 detail the Census Bureau
published in June 2026.

We score three candidates against the published 2025 detail:

| Candidate | What it is |
|---|---|
| `estimated` | V2024 detail aged forward one year by the engine, then scaled to the V2025 total (what `popfc.launch` does) |
| `aged_unscaled` | the same, before scaling to the total |
| `stale_scaled` | V2024 detail for 2024, not aged, scaled to the V2025 2025 total (the cheap fallback) |

**The error measure** is the share of the population sitting in the
wrong age × sex cell: `sum(|candidate − published|) / 2 / total`. Zero
means a perfect match.

**One benchmark matters for reading the result.** The Census Bureau
revises earlier years with each vintage. Vintage 2025 changed the age
structure it had published for 2024 in Vintage 2024. No fill-in method
that starts from Vintage 2024 detail can beat that revision, so §3
measures it.

This notebook is standalone (not part of `make run-all`). It reads raw
Census files and `data_interim/` outputs and writes nothing.
"""),
    code("""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from popfc.data.census import CENSUS_DIR, SYA_V2024_PATH, load_census_sya, load_pep_2020_plus
from popfc.launch import (
    build_component_history,
    build_launch_population,
    check_component_identities,
    check_launch_foots,
    make_engine_ager,
)
from popfc.models.migration import build_net_migration_rates
from popfc.models.mortality import survival_rates_from_life_table
from popfc.paths import DATA_INTERIM, FULL_FIPS

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

WASHINGTON = FULL_FIPS
TOP_CODE_AGE = 85
DETAIL_YEAR = 2024   # last year in the Vintage 2024 detail
LAUNCH_YEAR = 2025   # year of the Vintage 2025 total we foot to
"""),
    md("""
## 1. Inputs, restricted to what we would have had

- Age × sex detail: Vintage 2024 only.
- Net migration rates: rebuilt here from the Vintage 2024 detail (four
  year-pairs, 2020-21 through 2023-24), not the production rates, which
  now include the 2024-25 pair.
- Survival: the production schedule (NY 2022; USALEEP-adjusted for
  Washington). It does not depend on the population vintage.
- Fertility: the production ASFR schedule for 2024. **Small leak:** we
  computed that schedule from Vintage 2025 births and female population
  for 2024, not the Vintage 2024 figures. It affects only the age-0 cell.
- Control totals: Vintage 2025 county totals for 7/1/2025.
"""),
    code("""
old = load_census_sya(SYA_V2024_PATH)
old = old[old["kind"] == "estimate"].copy()
new = load_census_sya()
new = new[new["kind"] == "estimate"].copy()
print(f"V2024 detail: years {old['year'].min()}-{old['year'].max()}, vintage {old['vintage'].unique()}")
print(f"V2025 detail: years {new['year'].min()}-{new['year'].max()}, vintage {new['vintage'].unique()}")

totals = pd.read_parquet(DATA_INTERIM / "population_reconciled.parquet")
lt = pd.read_parquet(DATA_INTERIM / "life_tables.parquet")
survival = survival_rates_from_life_table(lt[lt["source"] == "nchs_nvsr"], top_code_age=TOP_CODE_AGE)
asfr = pd.read_parquet(DATA_INTERIM / "asfr.parquet")
asfr = asfr[asfr["year"] <= DETAIL_YEAR]

mig_v2024 = build_net_migration_rates(old, survival, top_code_age=TOP_CODE_AGE, state_geoid="36000")
print("migration rates rebuilt from V2024 detail:", mig_v2024["year_basis"].iloc[0])
"""),
    md("""
## 2. Build the 2025 launch population from Vintage 2024 detail
"""),
    code("""
ager = make_engine_ager(
    survival, asfr, mig_v2024,
    survival_geoid_for=lambda g: "36115" if g == WASHINGTON else "36000",
    top_code_age=TOP_CODE_AGE,
)
est = build_launch_population(old, totals, launch_year=LAUNCH_YEAR, ager=ager,
                              top_code_age=TOP_CODE_AGE)
check_launch_foots(est)
print(est.groupby(["value_status", "method"])["geoid"].nunique().rename("n_counties").to_string())
print()
print("Washington — the builder's own account:")
print(" ", est.loc[est["geoid"] == WASHINGTON, "notes"].iloc[0])
"""),
    code("""
actual = (new[new["year"] == LAUNCH_YEAR][["geoid", "sex", "age", "population"]]
          .rename(columns={"population": "published"}))
stale = (old[old["year"] == DETAIL_YEAR][["geoid", "sex", "age", "population"]]
         .rename(columns={"population": "stale"}))
df = (est[["geoid", "geography", "sex", "age", "population", "raw_population", "control_factor"]]
      .merge(actual, on=["geoid", "sex", "age"], validate="one_to_one")
      .merge(stale, on=["geoid", "sex", "age"], validate="one_to_one"))
df["county"] = df["geography"].str.replace(" County", "", regex=False)
for col in ("population", "raw_population", "published", "stale"):
    df[col] = df[col].astype(float)
df = df.rename(columns={"population": "estimated", "raw_population": "aged_unscaled"})
county_sums = df.groupby("geoid")[["published", "stale"]].transform("sum")
df["stale_scaled"] = df["stale"] * county_sums["published"] / county_sums["stale"]

CANDIDATES = ["estimated", "aged_unscaled", "stale_scaled"]

def misallocated_pct(d: pd.DataFrame, col: str, truth: str = "published") -> float:
    return 100.0 * (d[col] - d[truth]).abs().sum() / 2.0 / d[truth].sum()

assert len(df) == 62 * 2 * 86
"""),
    md("""
## 3. Benchmark: how much did the Census Bureau revise 2024 itself?

Compare the 2024 age × sex structure in Vintage 2024 with the 2024
structure in Vintage 2025, after scaling the older one to the newer
total. This is the error a fill-in would carry even if its one-year
ageing step were perfect.
"""),
    code("""
rev = (old[old["year"] == DETAIL_YEAR][["geoid", "geography", "sex", "age", "population"]]
       .rename(columns={"population": "v2024"})
       .merge(new[new["year"] == DETAIL_YEAR][["geoid", "sex", "age", "population"]]
              .rename(columns={"population": "v2025"}), on=["geoid", "sex", "age"]))
rev[["v2024", "v2025"]] = rev[["v2024", "v2025"]].astype(float)
rs = rev.groupby("geoid")[["v2024", "v2025"]].transform("sum")
rev["v2024_scaled"] = rev["v2024"] * rs["v2025"] / rs["v2024"]

revision_state = misallocated_pct(rev, "v2024_scaled", "v2025")
revision_wash = misallocated_pct(rev[rev["geoid"] == WASHINGTON], "v2024_scaled", "v2025")
revision_by_county = rev.groupby("geoid").apply(
    lambda d: misallocated_pct(d, "v2024_scaled", "v2025"), include_groups=False
).rename("revision_2024")
print(f"Census Bureau revision of the {DETAIL_YEAR} age × sex structure, V2024 → V2025:")
print(f"  all 62 NY counties: {revision_state:.2f}% of population moved between cells")
print(f"  Washington:         {revision_wash:.2f}%")
"""),
    md("""
## 4. Scores
"""),
    code("""
scores = pd.DataFrame({
    "all 62 counties": {c: misallocated_pct(df, c) for c in CANDIDATES},
    "Washington": {c: misallocated_pct(df[df["geoid"] == WASHINGTON], c) for c in CANDIDATES},
})
scores.loc["(benchmark) Census revision of 2024"] = [revision_state, revision_wash]
print("Share of population in the wrong age × sex cell (%), vs published V2025 detail for 2025:")
print(scores.round(2).to_string())

per_county = df.groupby(["geoid", "county"]).apply(
    lambda d: pd.Series({c: misallocated_pct(d, c) for c in CANDIDATES}
                        | {"control_factor": d["control_factor"].iloc[0],
                           "population": d["published"].sum()}),
    include_groups=False,
).reset_index().merge(revision_by_county.reset_index(), on="geoid")
n_better = int((per_county["estimated"] < per_county["stale_scaled"]).sum())
print()
print(f"Aged-forward beats stale-scaled in {n_better} of {len(per_county)} counties.")
print()
print("Counties with the largest fill-in error:")
print(per_county.nlargest(6, "estimated")
      [["geoid", "county", "population", "estimated", "stale_scaled", "revision_2024", "control_factor"]]
      .to_string(index=False, float_format=lambda x: f"{x:,.3f}" if x < 100 else f"{x:,.0f}"))
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

order = per_county.sort_values("estimated").reset_index(drop=True)
x = np.arange(len(order))
axes[0].scatter(x, order["stale_scaled"], s=16, color="C3", alpha=0.7, label="stale_scaled (not aged)")
axes[0].scatter(x, order["estimated"], s=16, color="C0", label="estimated (aged forward, scaled)")
axes[0].scatter(x, order["revision_2024"], s=10, color="grey", marker="x",
                label="Census revision of 2024 (benchmark)")
for _, r in order.tail(3).iterrows():
    axes[0].annotate(r["county"], (r.name, r["estimated"]), xytext=(-4, 6),
                     textcoords="offset points", ha="right", fontsize=8)
w_pos = int(order.index[order["geoid"] == WASHINGTON][0])
axes[0].annotate("Washington", (w_pos, order.loc[w_pos, "estimated"]), xytext=(0, 22),
                 textcoords="offset points", ha="center", fontsize=9,
                 arrowprops={"arrowstyle": "-", "color": "black", "linewidth": 0.6})
axes[0].set_xlabel("NY counties, sorted by fill-in error")
axes[0].set_ylabel("% of population in the wrong age × sex cell")
axes[0].set_title(f"Fill-in error for the {LAUNCH_YEAR} launch population, by county")
axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

axes[1].scatter(per_county["revision_2024"], per_county["estimated"], s=18, color="C0", alpha=0.8)
lim = float(max(per_county["revision_2024"].max(), per_county["estimated"].max())) * 1.05
axes[1].plot([0, lim], [0, lim], color="black", linewidth=0.6, linestyle="--",
             label="fill-in error = revision alone")
for _, r in per_county.nlargest(3, "estimated").iterrows():
    axes[1].annotate(r["county"], (r["revision_2024"], r["estimated"]), xytext=(5, -3),
                     textcoords="offset points", fontsize=8)
axes[1].set_xlabel("Census revision of the 2024 structure (%)")
axes[1].set_ylabel("fill-in error for 2025 (%)")
axes[1].set_title("Most of the fill-in error is the Census Bureau's own revision")
axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)
fig.tight_layout()
plt.show()
"""),
    md("""
## 5. Washington — where the errors sit
"""),
    code("""
BINS = [-1, 4, 17, 24, 44, 64, 74, 84, 200]
LABELS = ["0-4", "5-17", "18-24", "25-44", "45-64", "65-74", "75-84", "85+"]
w = df[df["geoid"] == WASHINGTON].copy()
w["age_group"] = pd.cut(w["age"], bins=BINS, labels=LABELS)
grp = w.groupby("age_group", observed=True)[["published", "estimated", "stale_scaled"]].sum()
grp["estimated_err"] = grp["estimated"] - grp["published"]
grp["estimated_err_pct"] = 100 * grp["estimated_err"] / grp["published"]
grp["stale_err"] = grp["stale_scaled"] - grp["published"]
grp["stale_err_pct"] = 100 * grp["stale_err"] / grp["published"]

wr = rev[rev["geoid"] == WASHINGTON].copy()
wr["age_group"] = pd.cut(wr["age"], bins=BINS, labels=LABELS)
rg = wr.groupby("age_group", observed=True)[["v2024", "v2025"]].sum()
grp["census_revision_of_2024_pct"] = 100 * (rg["v2025"] / rg["v2024"] - 1)

print(f"Washington {LAUNCH_YEAR} by age group — published vs candidates:")
print(grp.round(1).to_string())
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), sharey=True)
for ax, sex in zip(axes, ("F", "M")):
    s = w[w["sex"] == sex].sort_values("age")
    ax.bar(s["age"], s["stale_scaled"] - s["published"], color="C3", alpha=0.45,
           label="stale_scaled − published")
    ax.step(s["age"], s["estimated"] - s["published"], where="mid", color="C0", linewidth=1.4,
            label="estimated − published")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title(f"Washington {LAUNCH_YEAR}, {sex}: error by single year of age")
    ax.set_xlabel("age (top-coded at 85)")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("persons")
axes[0].legend(fontsize=8)
fig.tight_layout()
plt.show()
"""),
    md("""
## 6. Components of change: how good is an `estimated` birth, death, or migration figure?

`build_component_history` fills births, deaths, and migration for a year
the Census Bureau has not published. Under Vintage 2025 it has nothing
to fill, so we test it the same way as the population: hide published
values, estimate them, and compare.

**Two tests.**

- *Real-time*: Vintage 2024 components (through 2024) and Vintage 2024
  detail, plus the Vintage 2025 totals. Estimate 2025. This is the
  honest test, but it mixes method error with the Census Bureau's
  revision of 2024.
- *Hold-out*: Vintage 2025 throughout. For each of 2022-2025, hide that
  year's components, estimate them from earlier years, and compare.
  Four years of evidence, no revision noise.

**Two ways to estimate births and deaths.** `carried forward` (what the
builder does): last year's value unchanged. `age-adjusted` (the
alternative): last year's value times the change in the births or
deaths that fixed rates imply for the county's population.

**Net migration** is always the change in the published total minus
estimated natural change. The benchmark for it is `no footing`: carry
last year's published net migration forward, ignoring the new total.

**The error measure** is the sum over 62 counties of |estimate −
published|, as a percent of the sum of |published|.
"""),
    code("""
SURVIVAL_GEOID = lambda g: "36115" if g == WASHINGTON else "36000"
COUNTIES = sorted(new["geoid"].unique())
comp_all = pd.read_parquet(DATA_INTERIM / "county_components.parquet")
comp_v2025 = comp_all[(comp_all["source"] == "census_pep") & (comp_all["vintage"] == "v2025")]
comp_v2024 = load_pep_2020_plus(CENSUS_DIR / "2020-plus" / "co-est2024-alldata.csv")["components"]
print("V2024 components:", sorted(comp_v2024["vintage"].unique()),
      f"years {comp_v2024['year'].min()}-{comp_v2024['year'].max()}")

SCORED = ["births", "deaths", "net_mig", "international_mig", "domestic_mig"]
truth = comp_v2025[comp_v2025["geoid"].isin(COUNTIES)].pivot_table(
    index=["geoid", "year"], columns="measure", values="value").astype(float)

def fill(components, detail_frame, year, adjust):
    h = build_component_history(
        components[components["year"] < year], totals,
        launch_year=year, geoids=COUNTIES, adjust_for_age_structure=adjust,
        detail=detail_frame, survival=survival, survival_geoid_for=SURVIVAL_GEOID,
        top_code_age=TOP_CODE_AGE,
    )
    check_component_identities(h[h["year"] == year])
    y = h[h["year"] == year]
    assert (y["value_status"] != "observed").all()
    return y

tests = [("real-time V2024 -> 2025", comp_v2024, old, 2025)] + [
    (f"hold-out {y}", comp_v2025, new, y) for y in (2022, 2023, 2024, 2025)
]
filled = {}
rows = []
for label, components, detail_frame, year in tests:
    pub = truth.xs(year, level="year")
    for adjust, name in ((False, "carried forward"), (True, "age-adjusted")):
        y = fill(components, detail_frame, year, adjust)
        est_wide = y.pivot_table(index="geoid", columns="measure", values="value").astype(float)
        filled[(label, name)] = (y, est_wide, pub)
        for m in SCORED:
            rows.append({"test": label, "measure": m, "method": name,
                         "error_pct": 100 * (est_wide[m] - pub[m]).abs().sum() / pub[m].abs().sum()})
    last = components[components["year"] == year - 1].pivot_table(
        index="geoid", columns="measure", values="value").astype(float).reindex(pub.index)
    rows.append({"test": label, "measure": "net_mig", "method": "no footing",
                 "error_pct": 100 * (last["net_mig"] - pub["net_mig"]).abs().sum()
                              / pub["net_mig"].abs().sum()})
comp_scores = pd.DataFrame(rows)
table = comp_scores.pivot_table(index=["measure", "method"], columns="test", values="error_pct")
table["mean of hold-outs"] = table[[c for c in table.columns if c.startswith("hold-out")]].mean(axis=1)
print("Error as % of the published statewide sum of absolute values:")
print(table.round(1).to_string())
"""),
    code("""
# Washington: what the builder would have said for 2025, against what was published.
y_rt, est_rt, pub_rt = filled[("real-time V2024 -> 2025", "carried forward")]
y_ho, est_ho, pub_ho = filled[("hold-out 2025", "carried forward")]
wash_cmp = pd.DataFrame({
    "published (V2025)": pub_rt.loc[WASHINGTON, SCORED],
    "real-time estimate": est_rt.loc[WASHINGTON, SCORED],
    "hold-out estimate": est_ho.loc[WASHINGTON, SCORED],
}).round(0).astype(int)
wash_cmp.insert(0, "county", "Washington")
print("Washington County (36115), year ending 7/1/2025:")
print(wash_cmp.to_string())
print()
print("The builder's own account (real-time test):")
for _, r in y_rt[y_rt["geoid"] == WASHINGTON].iterrows():
    print(f"  {r['measure']} [{r['value_status']}, {r['method']}]: {r['notes']}")
"""),
    code("""
# Diagnostic: estimate vs published, one dot per county, real-time test.
fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
for ax, m in zip(axes[:3], ["births", "deaths", "net_mig"]):
    x, yv = pub_rt[m], est_rt[m].reindex(pub_rt.index)
    ax.scatter(x, yv, s=14, color="C0", alpha=0.7)
    ax.scatter(x[WASHINGTON], yv[WASHINGTON], s=70, color="C3", zorder=3, label="Washington")
    if m == "net_mig":
        ax.set_xscale("symlog", linthresh=100); ax.set_yscale("symlog", linthresh=100)
        lim = [min(x.min(), yv.min()) * 1.3, max(x.max(), yv.max()) * 1.3]
    else:
        ax.set_xscale("log"); ax.set_yscale("log")
        lim = [min(x.min(), yv.min()) * 0.8, max(x.max(), yv.max()) * 1.25]
    ax.plot(lim, lim, color="black", linewidth=0.6)
    worst = ((yv - x).abs() / x.abs().clip(lower=50)).nlargest(3).index
    for g in worst:
        ax.annotate(new.loc[new["geoid"] == g, "geography"].iloc[0].replace(" County", ""),
                    (x[g], yv[g]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_title(f"{m}, 2025: estimate vs published")
    ax.set_xlabel("published (Vintage 2025)"); ax.set_ylabel("filled in from Vintage 2024")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

ho = comp_scores[comp_scores["test"].str.startswith("hold-out")]
bars = ho.groupby(["measure", "method"])["error_pct"].mean().unstack("method").reindex(
    ["births", "deaths", "net_mig"])
bars[["carried forward", "age-adjusted"]].plot.bar(ax=axes[3], color=["C0", "C7"])
axes[3].set_title("Mean hold-out error, 2022-2025")
axes[3].set_ylabel("error, % of published"); axes[3].set_xlabel("")
axes[3].tick_params(axis="x", rotation=0); axes[3].grid(True, alpha=0.3)
fig.tight_layout()
plt.show()
"""),
    md("""
## What we learned

- **Ageing forward beats not ageing.** Scaling last year's structure to
  the new total leaves more people in the wrong cell than ageing it
  forward first, in nearly every county.
- **The fill-in error is about the size of the Census Bureau's own
  revision.** Vintage 2025 moved roughly as much population between
  age × sex cells for 2024 as the whole fill-in error for 2025. The two
  cannot be separated exactly, but the one-year ageing step adds little
  on top of the revision of its starting point.
- **Scaling to the total barely changes the fit.** `estimated` and
  `aged_unscaled` score almost the same. The scaling fixes the level,
  not the shape.
- **Where it is weakest.** Washington's school-age group (5-17) is the
  largest miss, and it matches the Census Bureau's upward revision of
  that group. Small counties and college counties (Otsego, Hamilton,
  Cortland, Tompkins) have the largest errors.
- **Components: footing to the total is what matters.** Net migration
  estimated as the change in the published total minus estimated
  natural change lands within a few percent of the published figure.
  Carrying last year's net migration forward misses by more than the
  figure itself, because county net migration swings from year to year.
- **Components: births and deaths are easy, and the simple method
  wins.** Carrying last year's value forward lands within a few percent.
  Adjusting for age structure does worse in most test years: an ageing
  population implies more deaths, but death rates fell after 2021, and
  birth rates fell too. The builder therefore carries forward.
- **Components: the domestic / international split is weak.** No method
  here predicts county international migration; errors are as large as
  the values. The builder says so in each filled row's `notes`.
- **So what.** An `estimated` launch population is usable for the three
  months each spring before the detail arrives, and the forecast should
  be rerun when the detail lands. The same holds for the `observed`
  case: next year's vintage will revise this year's detail by a similar
  amount.

## Assertions
"""),
    code("""
assert set(est["value_status"]) == {"estimated"}
assert set(est["year"]) == {LAUNCH_YEAR} and set(est["detail_year"]) == {DETAIL_YEAR}
assert (est["population"].astype(float) >= 0).all()
check_launch_foots(est)
foot = df.groupby("geoid")[["estimated", "published"]].sum()
assert np.allclose(foot["estimated"], foot["published"]), "estimated launch misses the published total"
assert scores.loc["estimated", "all 62 counties"] < scores.loc["stale_scaled", "all 62 counties"]
assert n_better > len(per_county) / 2
net = table.loc["net_mig"]
assert (net.loc["carried forward"] < net.loc["no footing"]).all(), "footing to the total should beat carrying net migration forward"
assert net.loc["carried forward", "mean of hold-outs"] < 15
assert table.loc[("births", "carried forward"), "mean of hold-outs"] < 5
assert table.loc[("deaths", "carried forward"), "mean of hold-outs"] < 5
print("OK — all assertions pass.")
"""),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3 (popfc)",
            "language": "python",
            "name": "popfc",
        },
        "language_info": {"name": "python"},
    }
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
