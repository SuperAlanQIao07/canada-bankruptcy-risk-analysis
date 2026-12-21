"""All analysis: trends, the FSAs that rose most, drivers, a difference-in-differences
event study on mortgage exposure, and an early-warning model.

Reads data/processed/*.parquet + data/interim/census_fsa.parquet.
Writes figures/*.png, reports/tables/*.csv and reports/results.json.
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

warnings.filterwarnings("ignore", category=FutureWarning)

# Colours (validated default palette from the dataviz guide)
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]           # ordinal blue, 5 steps
DIVERGING = "RdBu_r"                                                      # blue (fall) <-> red (rise)
LABELS = {
    "owner_mortgage_pct": "Owners with a mortgage (%)",
    "owner_burden30_pct": "Owners spending 30%+ on housing (%)",
    "tenant_burden30_pct": "Renters spending 30%+ on housing (%)",
    "renter_pct": "Renter households (%)",
    "hh_income_median": "Median household income ($)",
    "low_income_pct": "Low-income rate (%)",
    "unemployment_rate": "Unemployment rate 2021 (%)",
    "dwelling_value_median": "Median dwelling value ($)",
    "median_age": "Median age",
    "immigrant_pct": "Immigrants (%)",
    "rate_base": "Baseline insolvency rate",
}

TABLES = config.REPORTS / "tables"


def style(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold", pad=18 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT2)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> str:
    path = config.FIGURES / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"figures/{name}"


def load():
    p = config.PROCESSED
    month = pd.read_parquet(p / "fsa_month.parquet")
    change = pd.read_parquet(p / "fsa_change.parquet")
    nat = pd.read_parquet(p / "national_month.parquet")
    windows = pd.read_parquet(p / "windows.parquet").iloc[0]
    census = pd.read_parquet(config.INTERIM / "census_fsa.parquet")
    month["month_start"] = pd.to_datetime(month["month_start"])
    nat["month_start"] = pd.to_datetime(nat["month_start"])
    change = change.merge(census[["fsa", *config.FEATURES]], on="fsa", how="left")
    # DuckDB does not guarantee row order; sort so the cross-validation folds are the same every run
    month = month.sort_values(["fsa", "month_start"], ignore_index=True)
    change = change.sort_values("fsa", ignore_index=True)
    nat = nat.sort_values("month_start", ignore_index=True)
    return month, change, nat, windows, census


# ---------------------------------------------------------------------------
# 1. National trend, with the policy rate in its own panel (no dual axis)
# ---------------------------------------------------------------------------
def national_trend(nat: pd.DataFrame, res: dict) -> None:
    nat = nat.copy()
    nat["rate_3m"] = nat["consumer_rate_ann"].rolling(3, min_periods=1).mean()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    a1.plot(nat.month_start, nat.rate_3m, color=BLUE, lw=2)
    style(a1, "Consumer insolvencies per 1,000 adults (annualised, 3-month average)",
          "Bankruptcies + consumer proposals, FSAs with 2,000+ adults")
    a2.step(nat.month_start, nat.policy_rate, where="post", color=ORANGE, lw=2)
    style(a2, "Bank of Canada policy rate (%)")
    for ax in (a1, a2):
        ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-01"), color="#f2f2f2", zorder=0)
    a1.text(pd.Timestamp("2020-04-01"), a1.get_ylim()[1] * 0.95, "COVID support\nprograms", fontsize=8, color=TEXT2, va="top")
    a2.xaxis.set_major_locator(mdates.YearLocator())
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    res["figures"]["national_trend"] = save(fig, "01_national_trend.png")

    base = nat[nat.month_start.dt.year == config.BASELINE_YEAR]["consumer_total"].sum()
    latest = nat.tail(12)["consumer_total"].sum()
    # first cut after the peak of the hiking cycle
    hikes = nat[nat.month_start >= config.HIKE_START].dropna(subset=["policy_rate"])
    after = hikes[hikes.month_start > hikes[hikes.policy_rate == hikes.policy_rate.max()].month_start.max()]
    res["first_cut"] = f"{after.month_start.min():%Y-%m}" if len(after) else None
    res["national"] = {
        "filings_baseline_year": int(base),
        "filings_latest_12m": int(latest),
        "pct_change": round(100 * (latest / base - 1), 1) if base else None,
        "proposal_share_baseline": round(100 * nat[nat.month_start.dt.year == config.BASELINE_YEAR]["consumer_proposals"].sum() / base, 1) if base else None,
        "proposal_share_latest": round(100 * nat.tail(12)["consumer_proposals"].sum() / latest, 1) if latest else None,
    }


# ---------------------------------------------------------------------------
# 2. Where it rose most
# ---------------------------------------------------------------------------
def biggest_risers(change: pd.DataFrame, res: dict) -> None:
    cols = ["fsa", "province", "pop_15plus", "n_base", "n_latest", "rate_base", "rate_latest", "rate_change",
            "owner_mortgage_pct", "hh_income_median"]
    top = change.sort_values("rate_change", ascending=False)[cols].head(20)
    top.round(2).to_csv(TABLES / "top20_fsa_rate_change.csv", index=False)
    res["top10"] = top.head(10).round(2).to_dict(orient="records")

    prov = (change.groupby("province")
            .agg(fsas=("fsa", "count"), n_base=("n_base", "sum"), n_latest=("n_latest", "sum"), pop=("pop_15plus", "sum"))
            .assign(rate_base=lambda d: 1000 * d.n_base / d["pop"], rate_latest=lambda d: 1000 * d.n_latest / d["pop"])
            .assign(pct_change=lambda d: 100 * (d.n_latest / d.n_base - 1))
            .sort_values("pct_change", ascending=False))
    prov.round(2).to_csv(TABLES / "province_change.csv")
    res["province"] = prov.round(1).reset_index().to_dict(orient="records")
    res["n_fsa"] = int(len(change))
    res["share_fsa_up"] = round(100 * (change.rate_change > 0).mean(), 1)

    # Bar chart of the 15 biggest increases
    t = top.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(t.fsa + " (" + t.province + ")", t.rate_change, color=BLUE, height=0.6)
    for y, v in enumerate(t.rate_change):
        ax.text(v, y, f" +{v:.1f}", va="center", fontsize=8, color=TEXT)
    style(ax, "FSAs with the largest rise in consumer insolvency rate",
          f"Change in filings per 1,000 adults: {config.BASELINE_YEAR} vs latest 12 months")
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    res["figures"]["top_risers"] = save(fig, "02_top_risers.png")


# ---------------------------------------------------------------------------
# 3. Drivers: cross-sectional regression of the change on 2021 census traits
# ---------------------------------------------------------------------------
def drivers(change: pd.DataFrame, res: dict) -> None:
    d = change.dropna(subset=config.FEATURES + ["rate_change"]).copy()
    for f in config.FEATURES:
        d[f + "_z"] = (d[f] - d[f].mean()) / d[f].std()
    rhs = " + ".join(f + "_z" for f in config.FEATURES)
    # weighted by adult population so a few tiny FSAs don't dominate; province fixed effects
    m = smf.wls(f"rate_change ~ {rhs} + C(province)", data=d, weights=d.pop_15plus).fit(cov_type="HC3")
    coef = pd.DataFrame({"coef": m.params, "se": m.bse, "p": m.pvalues}).loc[[f + "_z" for f in config.FEATURES]]
    coef.index = [i[:-2] for i in coef.index]
    coef["label"] = coef.index.map(LABELS)
    coef = coef.sort_values("coef")
    coef.round(4).to_csv(TABLES / "driver_regression.csv")
    res["drivers"] = {"n": int(m.nobs), "r2": round(m.rsquared, 3),
                      "coef_per_sd": coef[["label", "coef", "se", "p"]].round(3).to_dict(orient="records")}

    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(coef))
    ax.axvline(0, color="#bdbdbd", lw=1)
    ax.errorbar(coef.coef, y, xerr=1.96 * coef.se, fmt="o", color=BLUE, ecolor="#9dc8f7", elinewidth=2, capsize=0, ms=7)
    ax.set_yticks(y, coef.label)
    style(ax, "What predicts a bigger rise in insolvency rate?",
          "Change per 1,000 adults for a 1-SD higher value, 95% CI; province fixed effects, weighted by population")
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    res["figures"]["drivers"] = save(fig, "03_drivers.png")


# ---------------------------------------------------------------------------
# 4. Mortgage exposure: quintile trends + difference-in-differences event study
# ---------------------------------------------------------------------------
def did_checks(y2: pd.DataFrame, month: pd.DataFrame) -> list[dict]:
    """The pooled DiD as one before/after difference per FSA, then with province controls
    (each province gets its own change over time) and with adult-population weights."""
    traits = month.drop_duplicates("fsa").set_index("fsa")[["province", "pop_15plus"]]
    d = y2.groupby(["fsa", "high", "post"]).rate.mean().unstack("post").dropna().reset_index("high")
    d["change"] = d[1] - d[0]
    d = d.join(traits)
    rows = []
    for name, rhs, weighted in [("no controls", "high", False), ("province controls", "high + C(province)", False),
                                ("province controls, population-weighted", "high + C(province)", True)]:
        w = d.pop_15plus if weighted else np.ones(len(d))
        m = smf.wls(f"change ~ {rhs}", data=d, weights=w).fit(cov_type="HC1")
        rows.append({"spec": name, "estimate": round(float(m.params["high"]), 3), "se": round(float(m.bse["high"]), 3),
                     "p": round(float(m.pvalues["high"]), 4), "n_fsa": int(m.nobs)})
    pd.DataFrame(rows).to_csv(TABLES / "did_robustness.csv", index=False)
    return rows


def mortgage_exposure(month: pd.DataFrame, census: pd.DataFrame, res: dict) -> None:
    m = month.merge(census[["fsa", "owner_mortgage_pct"]], on="fsa").dropna(subset=["owner_mortgage_pct"])
    fsas = m.drop_duplicates("fsa")[["fsa", "owner_mortgage_pct"]]
    fsas["q"] = pd.qcut(fsas.owner_mortgage_pct, config.QUANTILES, labels=False) + 1
    m = m.merge(fsas[["fsa", "q"]], on="fsa")
    m["year"] = m.month_start.dt.year

    # quintile series indexed to the baseline year (=100)
    qs = (m.groupby(["q", "month_start"]).apply(lambda g: 1000 * 12 * g.consumer_total.sum() / g.pop_15plus.sum(), include_groups=False)
          .rename("rate").reset_index())
    qs["rate"] = qs.groupby("q")["rate"].transform(lambda s: s.rolling(6, min_periods=1).mean())
    base = qs[qs.month_start.dt.year == config.BASELINE_YEAR].groupby("q")["rate"].mean()
    qs["index"] = 100 * qs.rate / qs.q.map(base)
    fig, ax = plt.subplots(figsize=(9, 5))
    for q in range(1, config.QUANTILES + 1):
        s = qs[qs.q == q]
        ax.plot(s.month_start, s["index"], color=SEQ[q - 1], lw=2, label=f"Q{q}")
        ax.text(s.month_start.iloc[-1], s["index"].iloc[-1], f"  Q{q}", color=TEXT, fontsize=8, va="center")
    ax.axhline(100, color="#bdbdbd", lw=1)
    ax.axvline(pd.Timestamp(config.HIKE_START), color=GRAY, lw=1, ls="--")
    ax.text(pd.Timestamp(config.HIKE_START), ax.get_ylim()[1], " first hike", color=TEXT2, fontsize=8, va="top")
    style(ax, "Insolvency rate by mortgage exposure, indexed to 2019 = 100",
          "FSAs in fifths by % of owners with a mortgage (2021 census), Q1 lowest to Q5 highest; 6-month average")
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    res["figures"]["mortgage_quintiles"] = save(fig, "04_mortgage_quintiles.png")

    # Event study on FSA-year panel: rate_iy = a_i + g_y + sum_k b_k * HighMortgage_i * 1[y=k]
    # High = top quintile, comparison = bottom quintile; 2019 is the reference year.
    y = (m[m.q.isin([1, config.QUANTILES])]
         .groupby(["fsa", "year", "q"])
         .agg(rate=("consumer_rate_ann", "mean")).reset_index())
    y["high"] = (y.q == config.QUANTILES).astype(int)
    years = sorted(y.year.unique())
    terms = []
    for k in years:
        if k == config.BASELINE_YEAR:
            continue
        y[f"hx{k}"] = y.high * (y.year == k)
        terms.append(f"hx{k}")
    es = smf.ols(f"rate ~ {' + '.join(terms)} + C(fsa) + C(year)", data=y).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(y.fsa)[0]})
    est = pd.DataFrame({"year": [int(t[2:]) for t in terms], "coef": es.params[terms].values, "se": es.bse[terms].values})
    est = pd.concat([est, pd.DataFrame({"year": [config.BASELINE_YEAR], "coef": [0.0], "se": [0.0]})]).sort_values("year")
    est.round(4).to_csv(TABLES / "event_study.csv", index=False)

    # Pooled DiD: post = years after the hiking cycle began (excluding the 2020-21 COVID years)
    y2 = y[~y.year.isin([2020, 2021])].copy()
    y2["post"] = (y2.year >= pd.Timestamp(config.HIKE_START).year + 1).astype(int)   # 2023+
    y2 = y2[(y2.year == config.BASELINE_YEAR) | (y2.post == 1)]
    did = smf.ols("rate ~ high:post + C(fsa) + C(year)", data=y2).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(y2.fsa)[0]})
    pre_gap = y2[(y2.post == 0)].groupby("high").rate.mean()
    res["did"] = {
        "comparison": f"top vs bottom quintile of owners with a mortgage ({config.BASELINE_YEAR} vs 2023+)",
        "estimate": round(float(did.params["high:post"]), 3),
        "se": round(float(did.bse["high:post"]), 3),
        "p": round(float(did.pvalues["high:post"]), 4),
        "baseline_rate_high": round(float(pre_gap.get(1, np.nan)), 2),
        "baseline_rate_low": round(float(pre_gap.get(0, np.nan)), 2),
        "n_fsa": int(y2.fsa.nunique()),
        "event_study": est.round(3).to_dict(orient="records"),
        "checks": did_checks(y2, month),
    }

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0, color="#bdbdbd", lw=1)
    ax.errorbar(est.year, est.coef, yerr=1.96 * est.se, fmt="o-", color=BLUE, ecolor="#9dc8f7", elinewidth=2, lw=2, ms=7, capsize=0)
    ax.axvspan(2019.5, 2021.5, color="#f2f2f2", zorder=0)
    style(ax, "Extra rise in high-mortgage FSAs vs low-mortgage FSAs",
          f"Event-study estimate, filings per 1,000 adults vs {config.BASELINE_YEAR}; FSA and year fixed effects, 95% CI")
    ax.set_xticks(est.year)
    res["figures"]["event_study"] = save(fig, "05_event_study.png")


# ---------------------------------------------------------------------------
# 5. Early-warning model: which FSAs end up in the top quintile of increases?
# ---------------------------------------------------------------------------
def early_warning(change: pd.DataFrame, res: dict) -> None:
    feats = config.FEATURES + ["rate_base"]
    d = change.dropna(subset=feats + ["rate_change"]).copy()
    d["target"] = (d.rate_change >= d.rate_change.quantile(0.8)).astype(int)
    X, yv = d[feats].values, d.target.values
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "gradient_boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, random_state=42),
    }
    out = {}
    for name, mdl in models.items():
        p = cross_val_predict(mdl, X, yv, cv=cv, method="predict_proba")[:, 1]
        out[name] = round(float(roc_auc_score(yv, p)), 3)
        d[f"p_{name}"] = p
    # Province-held-out check: train on other provinces, score one at a time (guards against geographic leakage)
    held = []
    for prov in d.province.dropna().unique():
        tr, te = d.province != prov, d.province == prov
        if d.loc[te, "target"].nunique() < 2 or te.sum() < 30:
            continue
        mdl = models["gradient_boosting"].fit(d.loc[tr, feats], d.loc[tr, "target"])
        held.append((prov, roc_auc_score(d.loc[te, "target"], mdl.predict_proba(d.loc[te, feats])[:, 1])))
    gb = models["gradient_boosting"].fit(X, yv)
    imp = permutation_importance(gb, X, yv, n_repeats=20, random_state=42, scoring="roc_auc")
    imp_df = pd.DataFrame({"feature": feats, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
    imp_df["label"] = imp_df.feature.map(LABELS)
    imp_df.round(4).to_csv(TABLES / "early_warning_importance.csv", index=False)
    d[["fsa", "province", "rate_change", "target", "p_logistic", "p_gradient_boosting"]].to_csv(TABLES / "early_warning_scores.csv", index=False)
    res["early_warning"] = {
        "target": "FSA in the top 20% of rate increases",
        "n": int(len(d)),
        "cv_auc": out,
        "province_holdout_auc": {p: round(a, 3) for p, a in held},
        "top_features": imp_df.head(5)[["label", "importance"]].round(4).to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# 6. Maps (needs geopandas and the StatCan FSA boundary file)
# ---------------------------------------------------------------------------
def maps(change: pd.DataFrame, res: dict) -> None:
    try:
        import geopandas as gpd
    except ImportError:
        print("  geopandas not installed, skipping maps")
        return
    files = sorted((config.RAW / "boundaries").glob("*"))
    if not files:
        print("  no boundary file, skipping maps")
        return
    g = gpd.read_file(f"zip://{files[0]}" if files[0].suffix == ".zip" else files[0])
    code = next(c for c in g.columns if c.upper() in ("CFSAUID", "FSA", "CFSAUID21"))
    g = g.rename(columns={code: "fsa"}).merge(change[["fsa", "rate_change"]], on="fsa", how="left")
    lim = np.nanpercentile(np.abs(g.rate_change), 95)
    for name, sel, title in [
        ("06_map_canada.png", g, "Change in consumer insolvency rate by FSA"),
        ("07_map_toronto.png", g[g.fsa.str[0] == "M"], "Toronto (FSAs starting with M)"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 7) if name.endswith("canada.png") else (8, 7))
        sel.plot(column="rate_change", cmap=DIVERGING, vmin=-lim, vmax=lim, ax=ax, linewidth=0.1, edgecolor="white",
                 legend=True, legend_kwds={"label": "Change per 1,000 adults", "shrink": 0.6},
                 missing_kwds={"color": "#efefef"})
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT)
        ax.text(0, -0.02, f"{config.BASELINE_YEAR} vs latest 12 months. Red = rise, blue = fall, grey = too small or no data.",
                transform=ax.transAxes, fontsize=8, color=TEXT2)
        res["figures"][name[3:-4]] = save(fig, name)


def main() -> dict:
    for d in (config.FIGURES, TABLES):
        d.mkdir(parents=True, exist_ok=True)
    month, change, nat, windows, census = load()
    res: dict = {"figures": {},
                 "windows": {"baseline": f"{windows.base_start:%Y-%m}..{windows.base_end:%Y-%m}",
                             "latest": f"{windows.latest_start:%Y-%m}..{windows.latest_end:%Y-%m}"}}
    for step in (national_trend, ):
        step(nat, res)
    biggest_risers(change, res)
    drivers(change, res)
    mortgage_exposure(month, census, res)
    early_warning(change, res)
    maps(change, res)
    (config.REPORTS / "results.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"  wrote reports/results.json and {len(res['figures'])} figures")
    return res


if __name__ == "__main__":
    main()
