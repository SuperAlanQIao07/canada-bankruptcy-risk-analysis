"""SYNTHETIC test data. Nothing here is real.

Builds small fake versions of every raw file (OSB workbooks in four different
layouts, a StatCan-style census CSV in a zip, a Bank of Canada Valet CSV and a
boundary shapefile) so the whole pipeline can be tested offline. The fake
filings have a planted effect: after 2022, FSAs with more mortgaged owners get
extra filings. The test checks that the analysis finds it.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

LETTERS = "ABCEGHJKLMNPRSTVXY"
SECOND = "ABCEGHJKLMNPRSTVWXYZ"
TYPES = ["consumer_bankruptcies", "consumer_proposals", "business_bankruptcies", "business_proposals"]
HEAD = {
    "consumer_bankruptcies": "Consumer Bankruptcies / Faillites de consommateurs",
    "consumer_proposals": "Consumer Proposals / Propositions de consommateurs",
    "business_bankruptcies": "Business Bankruptcies / Faillites d'entreprises",
    "business_proposals": "Business Proposals / Propositions d'entreprises",
}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
PLANTED_EFFECT = 1.5   # extra filings per 1,000 adults a year, per 10 points of mortgage share, from 2023


def fake_fsas(rng, n=320):
    codes = set()
    while len(codes) < n:
        codes.add(rng.choice(list(LETTERS)) + str(rng.integers(0, 10)) + rng.choice(list(SECOND)))
    return sorted(codes)


def make(root: Path, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    raw = root / "data" / "raw"
    for d in ("osb", "census", "boc", "boundaries"):
        (raw / d).mkdir(parents=True, exist_ok=True)

    fsas = fake_fsas(rng)
    n = len(fsas)
    census = pd.DataFrame({
        "fsa": fsas,
        "pop_total": rng.integers(3000, 40000, n),
        "owner_mortgage_pct": rng.uniform(30, 80, n).round(1),
        "hh_income_median": rng.normal(85000, 20000, n).round(-2),
    })
    census["pop_0_14"] = (census.pop_total * rng.uniform(0.1, 0.2, n)).astype(int)
    census["pop_15plus"] = census.pop_total - census.pop_0_14
    census.loc[:4, "pop_total"] = 1500          # a few tiny FSAs that should be filtered out
    census.loc[:4, "pop_0_14"] = 300

    # --- monthly filings with a planted post-2022 mortgage effect -----------------
    months = pd.date_range("2019-01-01", "2026-10-01", freq="MS")
    rows = []
    for _, c in census.iterrows():
        base = rng.uniform(2.0, 5.0)    # filings per 1,000 adults a year
        for m in months:
            covid = 0.6 if 2020 <= m.year <= 2021 else 1.0
            extra = PLANTED_EFFECT * (c.owner_mortgage_pct - 55) / 10 if m.year >= 2023 else 0.0
            lam = max(base * covid + extra, 0.2) * c.pop_15plus / 1000 / 12
            cb, cp = rng.poisson(lam * 0.35), rng.poisson(lam * 0.65)
            bb, bp = rng.poisson(0.05), rng.poisson(0.02)
            rows.append((c.fsa, m.year, m.month, cb, cp, bb, bp))
    osb = pd.DataFrame(rows, columns=["fsa", "year", "month", *TYPES])
    truth = osb.copy()
    # the OSB may leave out FSA-months with no filings
    osb = osb[(osb[TYPES].sum(axis=1) > 0)]

    for year, g in osb.groupby("year"):
        path = raw / "osb" / f"osb_fsa_monthly_{year}.xlsx"
        if year == 2019:          # shape B: one sheet per month, title rows above a two-row header
            with pd.ExcelWriter(path) as xw:
                for mo, gm in g.groupby("month"):
                    t = gm[["fsa", *TYPES]].rename(columns={"fsa": "FSA / RTA", **HEAD})
                    top = pd.DataFrame([["Insolvency statistics by FSA (SYNTHETIC)"], [MONTHS[mo - 1] + " 2019"]])
                    top.to_excel(xw, sheet_name=MONTHS[mo - 1], header=False, index=False)
                    t.to_excel(xw, sheet_name=MONTHS[mo - 1], startrow=3, index=False)
        elif year == 2024:        # shape C: rows FSA x type, months as columns
            long = g.melt(id_vars=["fsa", "month"], value_vars=TYPES, var_name="type", value_name="n")
            wide = long.pivot_table(index=["fsa", "type"], columns="month", values="n", aggfunc="sum").reset_index()
            wide["type"] = wide["type"].map(HEAD)
            wide.columns = ["FSA", "Insolvency type / Type"] + [f"{MONTHS[m - 1][:3]} 2024" for m in wide.columns[2:]]
            with pd.ExcelWriter(path) as xw:
                pd.DataFrame([["SYNTHETIC test file"]]).to_excel(xw, sheet_name="Data", header=False, index=False)
                wide.to_excel(xw, sheet_name="Data", startrow=2, index=False)
        elif year == 2022:        # shape D (the real layout): one sheet per province and month, month in a title row
            with pd.ExcelWriter(path) as xw:
                for (letter, mo), gm in g.groupby([g.fsa.str[0], "month"]):
                    body = gm[["fsa", *TYPES]].values.tolist()
                    k = next((i for i, r in enumerate(body) if r[1] >= 2), None)
                    if k is not None:     # the OSB sometimes splits an FSA over two rows
                        body[k][1] -= 1
                        body.insert(k + 1, [body[k][0], 1, 0, 0, 0])
                    total = ["Total"] + [sum(r[i] for r in body) for i in range(1, 5)]
                    rows_ = [["Provincial breakdown (SYNTHETIC)"], [f"Month: {MONTHS[mo - 1]} 2022"], [],
                             ["Code  Code", *[HEAD[t] for t in TYPES]], *body, total]
                    pd.DataFrame(rows_).to_excel(xw, sheet_name=f"{letter}{letter}_{letter}{letter} ({mo})", header=False, index=False)
        else:                     # shape A: long table, year + month columns, a notes sheet first
            t = g.rename(columns={"fsa": "Forward Sortation Area (FSA)", "year": "Year / Année",
                                  "month": "Month / Mois", **HEAD})
            t["Month / Mois"] = t["Month / Mois"].map(lambda m: MONTHS[m - 1])
            with pd.ExcelWriter(path) as xw:
                pd.DataFrame([["Notes: SYNTHETIC"]]).to_excel(xw, sheet_name="Notes", header=False, index=False)
                t.to_excel(xw, sheet_name="FSA", startrow=1, index=False)

    # --- census CSV, StatCan long format, latin-1, inside a zip -------------------
    from src import config
    other = {
        "median_age": lambda k: rng.uniform(32, 50, k).round(1),
        "low_income_pct": lambda k: rng.uniform(5, 25, k).round(1),
        "unemployment_rate": lambda k: rng.uniform(5, 14, k).round(1),
        "owner_burden30_pct": lambda k: rng.uniform(10, 35, k).round(1),
        "tenant_burden30_pct": lambda k: rng.uniform(25, 50, k).round(1),
        "owner_shelter_cost_median": lambda k: rng.uniform(900, 2500, k).round(-1),
        "dwelling_value_median": lambda k: rng.uniform(250000, 1300000, k).round(-3),
    }
    for col, f in other.items():
        census[col] = f(n)
    census["hh_tenure_total"] = (census.pop_total / 2.5).astype(int)
    census["hh_renter"] = (census.hh_tenure_total * rng.uniform(0.15, 0.6, n)).astype(int)
    census["homes_total"] = census.hh_tenure_total
    census["homes_new"] = (census.homes_total * rng.uniform(0.0, 0.3, n)).astype(int)
    census["immig_total"] = census.pop_total
    census["immigrants"] = (census.pop_total * rng.uniform(0.05, 0.5, n)).astype(int)

    lines = []
    for _, c in census.iterrows():
        cid = 0
        for col, name in config.CENSUS_VARS.items():
            cid += 1
            lines.append((2021, "x", c.fsa, "Forward sortation area", c.fsa, cid, "  " * (cid % 3) + name, c[col]))
            if name in ("0 to 14 years", "Renter"):   # names repeat later in the real profile
                cid += 1
                lines.append((2021, "x", c.fsa, "Forward sortation area", c.fsa, cid, "  " + name, -999))
    cdf = pd.DataFrame(lines, columns=["CENSUS_YEAR", "DGUID", "ALT_GEO_CODE", "GEO_LEVEL", "GEO_NAME",
                                       "CHARACTERISTIC_ID", "CHARACTERISTIC_NAME", "C1_COUNT_TOTAL"])
    buf = io.StringIO()
    cdf.to_csv(buf, index=False)
    with zipfile.ZipFile(raw / "census" / "census_2021_fsa_csv.zip", "w") as z:
        z.writestr("98-401-X2021013_English_CSV_data.csv", buf.getvalue().encode("latin-1"))

    # --- population estimates: every place grows 1.5% a year; one municipality per block of the FSA grid ---
    pop = raw / "population"
    pop.mkdir(exist_ok=True)
    grow = lambda base, y: round(base * 1.015 ** (y - 2021))  # noqa: E731
    places = [(sgc, p) for sgc, p in config.SGC_PROVINCE.items()]
    by_age = lambda codes, last: pd.DataFrame([(c, "Total - gender", a, f"{y}-07-01", grow(b, y)) for c in codes  # noqa: E731
                                              for a, b in (("All ages", 1_000_000), ("0 to 14 years", 150_000)) for y in range(2018, last + 1)],
                                             columns=["code", "Gender", "Age group", "date", "value"])
    by_age([s for s, _ in places], 2026).to_csv(pop / "province.csv", index=False)
    csds = [f"35{i:02d}001" for i in range(1, 11)]
    by_age(sorted({c[:4] for c in csds}), 2025).to_csv(pop / "cd.csv", index=False)
    pd.DataFrame([(c, f"{y}-07-01", grow(200_000, y)) for c in csds for y in range(2018, 2026)],
                 columns=["code", "date", "value"]).to_csv(pop / "csd.csv", index=False)
    pd.DataFrame([(s, f"{m:%Y-%m-%d}", 6.0 + int(s) % 3) for s, _ in places for m in pd.date_range("2018-12-01", "2026-11-01", freq="MS")],
                 columns=["code", "date", "value"]).to_csv(pop / "unemployment.csv", index=False)
    import geopandas as gpd
    from shapely.geometry import box
    gpd.GeoDataFrame({"CSDUID": csds}, geometry=[box(2 * i, 0, 2 * i + 2, 20) for i in range(10)], crs="EPSG:3347").to_file(
        pop / "csd_2021.geojson", driver="GeoJSON")

    # --- Bank of Canada Valet-style CSV -------------------------------------------
    rate = pd.Series(1.75, index=pd.date_range("2019-01-01", "2026-12-01", freq="MS"))
    rate["2020-03":"2022-02"] = 0.25
    rate["2022-03":"2022-12"] = np.linspace(0.5, 4.25, 10)
    rate["2023-01":"2024-05"] = 5.0
    rate["2024-06":] = np.linspace(4.75, 2.25, len(rate["2024-06":]))
    text = '"TERMS AND CONDITIONS"\n"https://example.invalid"\n\n"SERIES"\n"id","label","description"\n"V39079","Target","SYNTHETIC"\n\n"OBSERVATIONS"\n"date","V39079"\n'
    text += "\n".join(f'"{d:%Y-%m-%d}","{v:.2f}"' for d, v in rate.items())
    (raw / "boc" / "policy_rate_V39079.csv").write_text(text)

    # --- boundary file: a grid of squares -----------------------------------------
    try:
        import geopandas as gpd
        from shapely.geometry import box
        geoms = [box(i % 20, i // 20, i % 20 + 0.95, i // 20 + 0.95) for i in range(n)]
        g = gpd.GeoDataFrame({"CFSAUID": fsas}, geometry=geoms, crs="EPSG:3347")
        shp = root / "_shp"
        shp.mkdir(exist_ok=True)
        g.to_file(shp / "lfsa000b21a_e.shp")
        with zipfile.ZipFile(raw / "boundaries" / "lfsa000b21a_e.zip", "w") as z:
            for f in shp.iterdir():
                z.write(f, f.name)
    except ImportError:
        pass

    return {"fsas": fsas, "truth": truth, "census": census}
