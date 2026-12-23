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
import matplotlib.patheffects as pe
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
BLUE, ORANGE, GRAY, RED = "#257de0", "#f47230", "#8a8a8a", "#d9483b"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = "RdBu_r"                                                      # blue (fall) <-> red (rise)
PROVINCE_NAMES = {"BC": "British Columbia", "AB": "Alberta", "SK": "Saskatchewan", "MB": "Manitoba", "ON": "Ontario", "QC": "Quebec",
                  "NB": "New Brunswick", "NS": "Nova Scotia", "PE": "Prince Edward Island", "NL": "Newfoundland and Labrador"}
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
    "new_homes_pct": "Homes built 2016-2021 (%)",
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


def rate_change(base: float, latest: float) -> dict:
    return {"rate_base": round(float(base), 2), "rate_latest": round(float(latest), 2),
            "rate_pct_change": round(100 * (float(latest) / float(base) - 1), 1)}


def load():
    p = config.PROCESSED
    month = pd.read_parquet(p / "fsa_month.parquet")
    change = pd.read_parquet(p / "fsa_change.parquet")
    nat = pd.read_parquet(p / "national_month.parquet")
    windows = pd.read_parquet(p / "windows.parquet").iloc[0]
    census = pd.read_parquet(config.INTERIM / "census_fsa.parquet")
    month["month_start"] = pd.to_datetime(month["month_start"])
    nat["month_start"] = pd.to_datetime(nat["month_start"])
    prov = pd.read_parquet(p / "province_month.parquet")
    prov["month_start"] = pd.to_datetime(prov["month_start"])
    change = change.merge(census[["fsa", *config.FEATURES]], on="fsa", how="left")
    # DuckDB does not guarantee row order; sort so the cross-validation folds are the same every run
    month = month.sort_values(["fsa", "month_start"], ignore_index=True)
    change = change.sort_values("fsa", ignore_index=True)
    nat = nat.sort_values("month_start", ignore_index=True)
    return month, change, nat, prov, windows, census


# ---------------------------------------------------------------------------
# 1. National trend, with the policy rate in its own panel (no dual axis)
# ---------------------------------------------------------------------------
def national_trend(nat: pd.DataFrame, res: dict) -> None:
    nat = nat.copy()
    nat["rate_3m"] = nat["consumer_rate_ann"].rolling(3, min_periods=1).mean()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    a1.plot(nat.month_start, nat.rate_3m, color=BLUE, lw=2)
    style(a1, "Consumer insolvencies per 1,000 adults (annualised, 3-month average)",
          "Bankruptcies + consumer proposals; residents aged 15+, StatCan estimates updated every July")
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
        **rate_change(nat[nat.month_start.dt.year == config.BASELINE_YEAR].consumer_rate_ann.mean(), nat.tail(12).consumer_rate_ann.mean()),
        "proposal_share_baseline": round(100 * nat[nat.month_start.dt.year == config.BASELINE_YEAR]["consumer_proposals"].sum() / base, 1) if base else None,
        "proposal_share_latest": round(100 * nat.tail(12)["consumer_proposals"].sum() / latest, 1) if latest else None,
    }


# ---------------------------------------------------------------------------
# 2. Where it rose most
# ---------------------------------------------------------------------------
def biggest_risers(change: pd.DataFrame, res: dict) -> None:
    cols = ["fsa", "province", "pop_15plus", "n_base", "n_latest", "rate_base", "rate_latest", "rate_change",
            "owner_mortgage_pct", "new_homes_pct"]
    top = change.sort_values("rate_change", ascending=False)[cols].head(20)
    top.round(2).to_csv(TABLES / "top20_fsa_rate_change.csv", index=False)
    res["top10"] = top.head(10).round(2).to_dict(orient="records")
    est = change[change.new_homes_pct < 5].sort_values("rate_change", ascending=False)[cols].head(8)
    res["top_established"] = est.round(2).to_dict(orient="records")
    res["median_new_homes_pct"] = round(float(change.new_homes_pct.median()), 1)

    res["n_fsa"] = int(len(change))
    res["share_fsa_up"] = round(100 * (change.rate_change > 0).mean(), 1)


def provinces(prov: pd.DataFrame, res: dict) -> None:
    """Rates by province, split into bankruptcies and proposals, next to unemployment over the same months."""
    base, latest = prov[prov.month_start.dt.year == config.BASELINE_YEAR], prov[prov.month_start > prov.month_start.max() - pd.DateOffset(months=12)]
    b, l = (d.groupby("province").agg(bk=("bankruptcies", "sum"), pr=("proposals", "sum"), pop=("pop_15plus", "mean")) for d in (base, latest))
    out = pd.DataFrame({"n_base": b.bk + b.pr, "n_latest": l.bk + l.pr, "pop_base": b["pop"], "pop_latest": l["pop"],
                        "rate_base": 1000 * (b.bk + b.pr) / b["pop"], "rate_latest": 1000 * (l.bk + l.pr) / l["pop"],
                        "bankruptcy_rate_base": 1000 * b.bk / b["pop"], "bankruptcy_rate_latest": 1000 * l.bk / l["pop"],
                        "proposal_rate_base": 1000 * b.pr / b["pop"], "proposal_rate_latest": 1000 * l.pr / l["pop"]})
    out.insert(0, "rate_pct_change", 100 * (out.rate_latest / out.rate_base - 1))
    u = pd.read_csv(config.RAW / "population" / "unemployment.csv", dtype={"code": str}, parse_dates=["date"])
    u["province"] = u.code.map(config.SGC_PROVINCE)
    out["unemployment_base"] = u[u.date.isin(base.month_start)].groupby("province").value.mean()
    out["unemployment_latest"] = u[u.date.isin(latest.month_start)].groupby("province").value.mean()
    out = out.sort_values("rate_pct_change", ascending=False)
    out.round(2).to_csv(TABLES / "province_change.csv")
    res["province"] = out.round(2).reset_index().to_dict(orient="records")
    big = out[out.index.isin(PROVINCE_NAMES)]   # the ten provinces; territories have too few filings
    t = big.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([PROVINCE_NAMES[p] for p in t.index], t.rate_pct_change, color=np.where(t.rate_pct_change > 0, RED, BLUE), height=0.62)
    for y, (v, a, b) in enumerate(zip(t.rate_pct_change, t.rate_base, t.rate_latest)):
        ax.text(v + (0.8 if v > 0 else -0.8), y, f"{v:+.0f}%", va="center", ha="left" if v > 0 else "right", fontsize=10, color=TEXT, fontweight="bold")
        ax.text(1.02, y, f"{a:.1f} → {b:.1f}", va="center", fontsize=10, color=TEXT2, transform=ax.get_yaxis_transform())
    ax.text(1.02, len(t) - 0.35, "per 1,000", fontsize=9, color=TEXT2, transform=ax.get_yaxis_transform())
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_xlim(-46, 38); ax.set_xticks([]); ax.grid(visible=False)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, labelsize=10, labelcolor=TEXT)
    res["figures"]["provinces"] = save(fig, "02_provinces.png")
    res["province_links"] = {
        "n": int(len(big)),
        "corr_start_rate": round(float(big.rate_base.corr(big.rate_pct_change)), 2),
        "corr_unemployment_change": round(float((big.unemployment_latest - big.unemployment_base).corr(big.rate_pct_change)), 2),
    }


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
def did_checks(change: pd.DataFrame, high: pd.Series) -> list[dict]:
    """One before/after difference per FSA, high minus low mortgage: alone, with province controls
    (each province gets its own change over time) and with adult-population weights as well."""
    d = change.merge(high.rename("high"), left_on="fsa", right_index=True).dropna(subset=["change"])
    rows = []
    for name, rhs, weighted in [("no controls", "high", False), ("province controls", "high + C(province)", False),
                                ("province controls, population-weighted", "high + C(province)", True),
                                ("province and new-home controls", "high + C(province) + new_homes_pct", False)]:
        w = d.pop_15plus if weighted else np.ones(len(d))
        m = smf.wls(f"change ~ {rhs}", data=d, weights=w).fit(cov_type="HC1")
        rows.append({"spec": name, "estimate": round(float(m.params["high"]), 3), "se": round(float(m.bse["high"]), 3),
                     "p": round(float(m.pvalues["high"]), 4), "n_fsa": int(m.nobs)})
    return rows


def mortgage_exposure(month: pd.DataFrame, census: pd.DataFrame, res: dict) -> None:
    m = month.merge(census[["fsa", "owner_mortgage_pct"]], on="fsa").dropna(subset=["owner_mortgage_pct"])
    fsas = m.drop_duplicates("fsa")[["fsa", "owner_mortgage_pct"]]
    fsas["q"] = pd.qcut(fsas.owner_mortgage_pct, config.QUANTILES, labels=False) + 1
    m = m.merge(fsas[["fsa", "q"]], on="fsa")
    m["year"] = m.month_start.dt.year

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
    }

    # Three outcomes: the 2023+ average, the latest 12 months only, and the 2023+ average with population
    # frozen at the 2021 census, which shows how much of the gap was really population growth.
    high = fsas[fsas.q.isin([1, config.QUANTILES])].set_index("fsa").q.eq(config.QUANTILES).astype(int)
    info = month.drop_duplicates("fsa")[["fsa", "province", "pop_15plus"]].merge(census[["fsa", "new_homes_pct"]], on="fsa")
    end = month.month_start.max()
    yearly = y2.groupby(["fsa", "post"]).rate.mean().unstack("post")
    froz = m[m.q.isin([1, config.QUANTILES])].merge(census[["fsa", "pop_15plus"]].rename(columns={"pop_15plus": "pop21"}), on="fsa")
    froz["rate"] = 12000 * froz.consumer_total / froz.pop21
    fy = froz[froz.year.isin(y2.year.unique())].groupby(["fsa", "year"]).rate.mean().reset_index()
    fy = fy.assign(post=(fy.year > config.BASELINE_YEAR).astype(int)).groupby(["fsa", "post"]).rate.mean().unstack("post")
    outcomes = {"checks": yearly[1] - yearly[0],
                "checks_latest_12m": window_rates(month, end) - window_rates(month, pd.Timestamp(config.BASELINE_YEAR, 12, 1)),
                "checks_population_frozen_2021": fy[1] - fy[0]}
    for key, ch in outcomes.items():
        res["did"][key] = did_checks(info.assign(change=info.fsa.map(ch)), high)

    # The same result as a size: how far each fifth sits above or below the average rate
    w = month.merge(fsas[["fsa", "q"]], on="fsa")
    lvl = {}
    for name, sel in [("base", w.month_start.dt.year == config.BASELINE_YEAR), ("latest", w.month_start > w.month_start.max() - pd.DateOffset(months=12))]:
        t = w[sel].groupby("q")[["consumer_total", "pop_15plus"]].sum()
        rate = 12000 * t.consumer_total / t.pop_15plus
        avg = 12000 * t.consumer_total.sum() / t.pop_15plus.sum()
        lvl[name] = {"average": round(float(avg), 2), "high": round(float(rate[config.QUANTILES]), 2), "low": round(float(rate[1]), 2),
                     "high_vs_average_pct": round(float(100 * (rate[config.QUANTILES] / avg - 1)), 1),
                     "low_vs_average_pct": round(float(100 * (rate[1] / avg - 1)), 1)}
    res["did"]["levels"] = lvl
    table = []
    for key in outcomes:
        for c in res["did"][key]:
            c["pct_of_average"] = round(100 * c["estimate"] / lvl["base"]["average"], 1)
            table.append({"outcome": key.replace("checks_", "").replace("checks", "2023_onward"), **c})
    pd.DataFrame(table).to_csv(TABLES / "did_robustness.csv", index=False)

    c0, c1 = res["did"]["checks_population_frozen_2021"], res["did"]["checks"]
    steps = [("Population frozen at the 2021 census", c0[0]), ("Population updated to 2026", c1[0]),
             ("… and compared within provinces", c1[1]), ("… and allowing for new housing", c1[3])]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.axvline(0, color="#8a8a8a", lw=1)
    for y, (name, c) in enumerate(reversed(steps)):
        clear = c["p"] < 0.05
        ax.plot([c["estimate"] - 1.96 * c["se"], c["estimate"] + 1.96 * c["se"]], [y, y], color=BLUE if clear else "#b9b9b9", lw=3, solid_capstyle="round")
        ax.plot(c["estimate"], y, "o", color=BLUE if clear else GRAY, ms=10)
        ax.text(c["estimate"], y + 0.2, f"{c['estimate']:+.2f}", ha="center", fontsize=10, color=TEXT, fontweight="bold")
    ax.set_yticks(range(len(steps)), [n for n, _ in reversed(steps)]); ax.set_ylim(-0.5, len(steps) - 0.4)
    ax.set_xlabel("Extra change in filings per 1,000 adults, high- minus low-mortgage areas (95% interval)", fontsize=9, color=TEXT2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, labelsize=10, labelcolor=TEXT); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    res["figures"]["mortgage_gap"] = save(fig, "04_mortgage_gap.png")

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
def window_rates(month: pd.DataFrame, end: pd.Timestamp) -> pd.Series:
    """Filings per 1,000 adults in the 12 months up to and including `end`."""
    d = month[(month.month_start <= end) & (month.month_start > end - pd.DateOffset(months=12))].groupby("fsa")[["consumer_total", "pop_15plus"]].sum()
    return 12000 * d.consumer_total / d.pop_15plus


def top_fifth(x: pd.Series) -> pd.Series:
    return (x >= x.quantile(0.8)).astype(int)


def make_models() -> dict:
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "gradient_boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, random_state=42),
    }


def early_warning(change: pd.DataFrame, month: pd.DataFrame, res: dict) -> None:
    feats = config.FEATURES + ["rate_base"]
    end = month.month_start.max()
    year = pd.DateOffset(months=12)
    r0, r1, r2, r3 = (window_rates(month, end - i * year) for i in range(4))
    d = change.dropna(subset=feats + ["rate_change"]).copy()
    d["target"] = top_fifth(d.rate_change)
    X, yv = d[feats].values, d.target.values
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models, out = make_models(), {}
    for name, mdl in models.items():
        p = cross_val_predict(mdl, X, yv, cv=cv, method="predict_proba")[:, 1]
        out[name] = round(float(roc_auc_score(yv, p)), 3)
        d[f"p_{name}"] = p
    # Simple rules scored on the same target
    rules = {"last_year_rise": d.fsa.map(r0 - r1), "low_2019_rate": -d.rate_base}
    simple = {k: round(float(roc_auc_score(yv, v)), 3) for k, v in rules.items()}
    # Province-held-out check: train on other provinces, score one at a time (guards against geographic leakage)
    held = []
    for prov in d.province.dropna().unique():
        tr, te = d.province != prov, d.province == prov
        if d.loc[te, "target"].nunique() < 2 or te.sum() < 30:
            continue
        mdl = models["gradient_boosting"].fit(d.loc[tr, feats], d.loc[tr, "target"])
        held.append((prov, roc_auc_score(d.loc[te, "target"], mdl.predict_proba(d.loc[te, feats])[:, 1])))
    # Importance: how much AUC drops on areas left out of training when one feature is shuffled
    drops = np.mean([permutation_importance(make_models()["gradient_boosting"].fit(X[a], yv[a]), X[b], yv[b], n_repeats=10,
                                            random_state=42, scoring="roc_auc").importances_mean for a, b in cv.split(X, yv)], axis=0)
    imp_df = pd.DataFrame({"feature": feats, "importance": drops}).sort_values("importance", ascending=False)
    imp_df["label"] = imp_df.feature.map(LABELS)
    imp_df.round(4).to_csv(TABLES / "early_warning_importance.csv", index=False)
    d[["fsa", "province", "rate_change", "target", "p_logistic", "p_gradient_boosting"]].to_csv(TABLES / "early_warning_scores.csv", index=False)

    # Test on a later year: learn from last year's rises, then rank this year's before seeing them.
    # Inputs are only what was known when each year began: census traits, the latest rate and the latest rise.
    fcols = config.FEATURES + ["rate_now", "rise_now"]
    frame = lambda nxt, now, before: (change.set_index("fsa")[config.FEATURES].assign(  # noqa: E731
        rate_now=now, rise_now=now - before, y=top_fifth(nxt - now)).dropna())
    train, test = frame(r1, r2, r3), frame(r0, r1, r2)
    later = {}
    for name, mdl in make_models().items():
        later[name] = round(float(roc_auc_score(test.y, mdl.fit(train[fcols], train.y).predict_proba(test[fcols])[:, 1])), 3)
    m0 = make_models()["logistic"].fit(train[config.FEATURES], train.y)
    later["logistic_census_only"] = round(float(roc_auc_score(test.y, m0.predict_proba(test[config.FEATURES])[:, 1])), 3)
    later["rule_last_year_rise"] = round(float(roc_auc_score(test.y, test.rise_now)), 3)
    later["rule_last_year_fall"] = round(1 - later["rule_last_year_rise"], 3)
    later["rule_highest_rate"] = round(float(roc_auc_score(test.y, test.rate_now)), 3)
    res["early_warning"] = {
        "target": "FSA in the top 20% of rate increases",
        "n": int(len(d)),
        "cv_auc": out,
        "simple_rule_auc": simple,
        "province_holdout_auc": {p: round(a, 3) for p, a in held},
        "top_features": imp_df.head(5)[["label", "importance"]].round(4).to_dict(orient="records"),
        "next_year_test": {"n": int(len(test)), "trained_on_rises_to": f"{end - year:%Y-%m}", "tested_on_rises_to": f"{end:%Y-%m}", "auc": later},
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
    base = config.BASELINE_YEAR
    for name, sel, title in [
        ("06_map_canada.png", g, "Change in consumer insolvency rate by FSA"),
        ("07_map_toronto.png", g[g.fsa.str[0] == "M"], "Toronto: change in consumer insolvency rate by postal area"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 7) if name.endswith("canada.png") else (9, 5.4))
        toronto = name.endswith("toronto.png")
        big = 14 if toronto else 11
        sel.plot(column="rate_change", cmap=DIVERGING, vmin=-lim, vmax=lim, ax=ax, linewidth=0.3, edgecolor="white",
                 legend=True, legend_kwds={"label": "Change per 1,000 adults", "shrink": 0.6},
                 missing_kwds={"color": "#e2e2e2"})
        bar = fig.axes[-1]
        bar.tick_params(labelsize=big); bar.yaxis.label.set_size(big)
        if toronto:
            for _, t in sel.nlargest(3, "rate_change").iterrows():
                p = t.geometry.representative_point()
                ax.annotate(t.fsa, (p.x, p.y), ha="center", va="center", fontsize=13, color=TEXT, fontweight="bold",
                            path_effects=[pe.withStroke(linewidth=3, foreground="white")])
        ax.set_axis_off()
        if not toronto:   # the Toronto map gets its title and note from the page it is placed on
            ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=TEXT)
            ax.text(0, -0.02, f"{base} vs latest 12 months. Red = rise, blue = fall, grey = too few residents.",
                    transform=ax.transAxes, fontsize=big, color=TEXT2)
        res["figures"][name[3:-4]] = save(fig, name)
    tor = change[change.fsa.str[0] == "M"]
    t0, t1 = (1000 * tor[n].sum() / tor[p].sum() for n, p in (("n_base", "pop_base"), ("n_latest", "pop_15plus")))
    res["toronto"] = {**rate_change(t0, t1), "n_fsa": int(len(tor)), "n_up": int((tor.rate_change > 0).sum()),
                      "top": tor.nlargest(3, "rate_change")[["fsa", "rate_base", "rate_latest"]].round(1).to_dict(orient="records")}


def main() -> dict:
    for d in (config.FIGURES, TABLES):
        d.mkdir(parents=True, exist_ok=True)
    month, change, nat, prov, windows, census = load()
    res: dict = {"figures": {},
                 "windows": {"baseline": f"{windows.base_start:%Y-%m}..{windows.base_end:%Y-%m}",
                             "latest": f"{windows.latest_start:%Y-%m}..{windows.latest_end:%Y-%m}"}}
    for step in (national_trend, ):
        step(nat, res)
    biggest_risers(change, res)
    provinces(prov, res)
    drivers(change, res)
    mortgage_exposure(month, census, res)
    early_warning(change, month, res)
    maps(change, res)
    (config.REPORTS / "results.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"  wrote reports/results.json and {len(res['figures'])} figures")
    return res


if __name__ == "__main__":
    main()
