"""Bring the 2021 adult population of every FSA up to date, month by month.

No population estimate is published for postal areas after the census. Each FSA is laid over the 2021
municipalities (census subdivisions, CSDs) it covers, and its census count grows at the average pace of
those municipalities, weighted by how many of its people each one is likely to hold. Municipal estimates have
no age detail, so the change in the adult share comes from the surrounding census division. Municipal
estimates stop a year before the provincial ones; the last stretch uses the province's adult growth.

Writes data/interim/population_fsa.parquet (fsa, month_start, pop_15plus) and population_province.parquet.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from . import config

CENSUS_YEAR = 2021
PEOPLE_PER_POINT = 200


def adults(name: str) -> pd.DataFrame:
    """Residents aged 15+ and the total on July 1: one row per place and year."""
    d = pd.read_csv(config.RAW / "population" / name, dtype={"code": str})
    d["year"] = pd.to_datetime(d.date).dt.year
    w = d.pivot_table(index=["code", "year"], columns="Age group", values="value")
    return pd.DataFrame({"adult": w["All ages"] - w["0 to 14 years"], "total": w["All ages"]})


def overlap_weights(census: pd.DataFrame, csd_total: pd.DataFrame) -> pd.DataFrame:
    """Share of each FSA's people that falls in each municipality. Every municipality gets random points in
    proportion to its population, and each point counts for the FSA it lands in."""
    path = next(iter(sorted((config.RAW / "boundaries").glob("*"))))
    fsa = gpd.read_file(f"zip://{path}" if path.suffix == ".zip" else path)
    code = next(c for c in fsa.columns if c.upper().startswith("CFSAUID"))
    csd = gpd.read_file(config.RAW / "population" / "csd_2021.geojson")
    csd["people"] = csd.CSDUID.map(csd_total[CENSUS_YEAR])
    csd = csd[csd.people > 0]
    n = (20 + csd.people / PEOPLE_PER_POINT).astype(int).to_numpy()
    rng, rows = np.random.default_rng(42), []
    for geom, k, uid, people in zip(csd.geometry.make_valid(), n, csd.CSDUID, csd.people):
        shapely.prepare(geom)
        x0, y0, x1, y1 = geom.bounds
        xy = np.empty((0, 2))
        while len(xy) < k:
            t = rng.uniform((x0, y0), (x1, y1), (4 * k, 2))
            xy = np.vstack([xy, t[shapely.contains_xy(geom, t)]])
        rows.append(pd.DataFrame({"x": xy[:k, 0], "y": xy[:k, 1], "csd": uid, "people": people / k}))
    pts = pd.concat(rows, ignore_index=True)
    keep = fsa[code].isin(census.fsa).to_numpy()
    codes, tree = fsa[code].to_numpy()[keep], shapely.STRtree(fsa.geometry.make_valid().to_numpy()[keep])
    i, j = tree.query(shapely.points(pts.x, pts.y), predicate="within")
    o = pts.iloc[i].assign(fsa=codes[j]).groupby(["fsa", "csd"], as_index=False).people.sum()
    o["w"] = o.people / o.groupby("fsa").people.transform("sum")
    return o[["fsa", "csd", "w"]]


def monthly(yearly: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """July 1 values (columns = years) to months: straight line between them, flat after the last one."""
    x = np.array([m.year + (m.month - 0.5) / 12 for m in months])     # middle of each month
    at = np.array([y + 0.5 for y in yearly.columns])
    return pd.DataFrame([np.interp(x, at, r) for r in yearly.values], index=yearly.index, columns=months)


def main() -> None:
    census = pd.read_parquet(config.INTERIM / "census_fsa.parquet")
    osb = pd.read_parquet(config.INTERIM / "osb_monthly.parquet")
    months = pd.date_range(f"{osb.year.min()}-01-01", pd.to_datetime(dict(year=osb.year, month=osb.month, day=1)).max(), freq="MS")

    prov = adults("province.csv")
    prov = prov[prov.index.get_level_values("code").isin(config.SGC_PROVINCE)].reset_index()
    prov["province"] = prov.code.map(config.SGC_PROVINCE)
    prov = prov.groupby(["province", "year"]).adult.sum().unstack()

    cd = adults("cd.csv")
    share = (cd.adult / cd.total).unstack()
    csd = pd.read_csv(config.RAW / "population" / "csd.csv", dtype={"code": str})
    csd = csd[csd.code.str.len() == 7]
    csd = csd.assign(year=pd.to_datetime(csd.date).dt.year).pivot_table(index="code", columns="year", values="value")

    w = overlap_weights(census, csd)
    years = [y for y in csd.columns if y >= config.BASELINE_YEAR - 1]
    growth = csd[years].div(csd[CENSUS_YEAR], axis=0)
    age = share[years].div(share[CENSUS_YEAR], axis=0)
    g = growth.reindex(w.csd).values * age.reindex(w.csd.str[:4]).fillna(1).values
    fsa = pd.DataFrame(g, columns=years).mul(w.w.values, axis=0).groupby(w.fsa.values).sum(min_count=1)
    fsa = fsa.reindex(census.fsa)
    for y in [y for y in prov.columns if y > years[-1]]:
        fsa[y] = fsa[y - 1] * census.set_index("fsa").province.map(prov[y] / prov[y - 1])
    missing = fsa[CENSUS_YEAR].isna()
    by_prov = prov.div(prov[CENSUS_YEAR], axis=0)
    fsa[missing] = by_prov.reindex(census.set_index("fsa").province[missing]).reindex(columns=fsa.columns).values
    pop = fsa.mul(census.set_index("fsa").pop_15plus, axis=0)

    long = lambda d, key: monthly(d, months).rename_axis(key).melt(ignore_index=False, var_name="month_start", value_name="pop_15plus").reset_index()  # noqa: E731
    long(pop, "fsa").dropna().to_parquet(config.INTERIM / "population_fsa.parquet", index=False)
    long(prov, "province").to_parquet(config.INTERIM / "population_province.parquet", index=False)
    print(f"  {len(pop):,} FSAs, {w.csd.nunique():,} municipalities, July 1 estimates to {years[-1]} "
          f"(provinces to {prov.columns[-1]}); {int(missing.sum())} FSAs use provincial growth only")
    # check: the FSA counts should grow like the official provincial totals
    chk = pop.groupby(census.set_index("fsa").province).sum()
    last = prov.columns[-1]
    print("  growth 2019 to", last, "- FSAs vs official:", ", ".join(
        f"{p} {100 * (chk.loc[p, last] / chk.loc[p, 2019] - 1):.1f}/{100 * (prov.loc[p, last] / prov.loc[p, 2019] - 1):.1f}%" for p in prov.index if p in chk.index))


if __name__ == "__main__":
    main()
