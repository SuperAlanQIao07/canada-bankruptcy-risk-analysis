"""Write the findings, the one-page business summary and resume bullets from reports/results.json.

Every number in these files comes from results.json, so re-running the pipeline
on new data refreshes the write-ups. The numbers refresh but the argument does not:
re-read the wording whenever the data change.
"""
import json

from . import config

MIN_BASE_FILINGS = 500   # provinces below this in the baseline year are left out of the headline


def signed(x, d=1):
    return f"{x:+.{d}f}" if x is not None else "n/a"


def pval(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def main() -> None:
    r = json.loads((config.REPORTS / "results.json").read_text())
    nat, did, ew, drv, w = r["national"], r["did"], r["early_warning"], r["drivers"], r["windows"]
    raw, prov, provw = did["checks"]
    base = config.BASELINE_YEAR

    strongest = sorted(drv["coef_per_sd"], key=lambda c: -abs(c["coef"]))[:3]
    traits = "; ".join(f"{c['label']} {signed(c['coef'], 2)} ({pval(c['p'])})" for c in strongest)
    top5 = ", ".join(f"{t['fsa']} ({t['province']})" for t in r["top10"][:5])

    big = [p for p in r["province"] if p["n_base"] >= MIN_BASE_FILINGS]
    small = [p for p in r["province"] if p["n_base"] < MIN_BASE_FILINGS]
    listed = lambda ps: ", ".join(f"{p['province']} {signed(p['pct_change'])}%" for p in ps) or "none"  # noqa: E731
    up = listed([p for p in big if p["pct_change"] > 0])
    down = listed([p for p in reversed(big) if p["pct_change"] <= 0])
    small_note = (" Left out because the counts are small: " + ", ".join(
        f"{p['province']} ({p['n_base']:.0f} to {p['n_latest']:.0f} filings)" for p in small) + ".") if small else ""

    # first year from which the high-minus-low gap stays clearly above zero
    clear = None
    for e in reversed([e for e in did["event_study"] if e["year"] > base]):
        if e["coef"] - 1.96 * e["se"] <= 0:
            break
        clear = e["year"]
    timing = f"The gap is statistically clear only from {clear} on" if clear else "The gap is not clear in the latest year"
    if clear and r.get("first_cut"):
        timing += f"; the Bank of Canada's first cut after the peak was {r['first_cut']}"
    checks_agree = all(c["estimate"] * raw["estimate"] > 0 and c["p"] < 0.05 for c in did["checks"])
    verdict = ("It stays statistically clear, but the size depends on the specification."
               if checks_agree else "It does not hold up in every specification.")

    auc = ew["cv_auc"]
    held = ew["province_holdout_auc"]
    held_txt = f"{min(held.values())} to {max(held.values())}" if held else "n/a"
    held_all = ", ".join(f"{p} {a}" for p, a in sorted(held.items(), key=lambda x: x[1]))

    findings = f"""# Findings

Baseline window: **{w['baseline']}**. Latest window: **{w['latest']}**. Unit: consumer insolvencies
(bankruptcies + consumer proposals) per 1,000 residents aged 15+, using 2021 census population.
{r['n_fsa']:,} FSAs with at least {config.MIN_ADULT_POP:,} adults.

1. **National level.** Consumer filings in these FSAs went from {nat['filings_baseline_year']:,} in {base} to
   {nat['filings_latest_12m']:,} in the latest 12 months ({signed(nat['pct_change'])}%). Consumer proposals went from
   {nat['proposal_share_baseline']}% to {nat['proposal_share_latest']}% of filings.
2. **Provinces moved in different directions.** The rate rose in {r['share_fsa_up']}% of FSAs. Filings up: {up}.
   Filings down: {down}.{small_note}
   Full table: `reports/tables/province_change.csv`.
3. **Largest rises by FSA.** {top5} (`reports/tables/top20_fsa_rate_change.csv`). Read this list with
   care: population is fixed at 2021, so an FSA that has added many residents since then shows a higher
   rate even if risk per person did not change. The ranking is not corrected for this.
4. **Mortgage exposure is associated with a larger rise.** Between {base} and 2023+, the change in the
   rate was {signed(raw['estimate'], 2)} per 1,000 adults in the fifth of FSAs with the most mortgaged owners, relative
   to the fifth with the fewest. {verdict}

   | Specification | Difference per 1,000 adults | SE | p |
   |---|---|---|---|
""" + "\n".join(f"   | {c['spec'].capitalize()} | {signed(c['estimate'], 2)} | {c['se']:.2f} | {pval(c['p'])[2:].lstrip('= ')} |"
                for c in did["checks"]) + f"""

   {timing}. {base} is the only normal pre-hike year in the data, so whether the two groups were already
   on the same path cannot be tested. This is an association, not an estimate of the effect of rate hikes.
   Year by year: `figures/05_event_study.png`.
5. **Census traits that go with a larger rise (R² = {drv['r2']}, province controls included).** Strongest
   associations, per 1 SD: {traits}.
6. **Ranking hot spots.** From 2021 census traits and the {base} rate, a gradient-boosting model picks out
   the FSAs in the top 20% of increases with cross-validated AUC {auc['gradient_boosting']} (logistic regression:
   {auc['logistic']}). In provinces it was not trained on, AUC ranges from {held_txt} ({held_all}).
   It has not been tested on a later period, so it is not evidence of forecasting ability.

## Limits

- Census traits and population are held at 2021. Rates in fast-growing FSAs are overstated in later years,
  possibly by a lot.
- Filings are counted where the debtor lived when filing; this is not a loan-level default rate.
- The mortgage comparison is between groups that also differ in age, income and how urban they are.
- 2020-2021 are shown but left out of the pooled comparison because COVID support programs pushed filings
  down everywhere.
"""
    (config.REPORTS / "findings.md").write_text(findings)

    one_pager = f"""# Where consumer insolvencies have risen since {base}
*One-page summary for a retail credit risk audience. Data: OSB insolvency filings by FSA, 2021 Census, Bank of Canada.*

**Bottom line.** Consumer insolvency filings are {abs(nat['pct_change'])}% {'above' if nat['pct_change'] >= 0 else 'below'} their {base} level ({w['latest']}), but the
national figure hides a split between provinces. Up: {up}. Down: {down}.
The rate rose in {r['share_fsa_up']}% of {r['n_fsa']:,} neighbourhoods.

**What goes with a larger rise.** Per 1 SD, within provinces: {traits}.
Areas with the most mortgaged owners changed by {signed(raw['estimate'], 2)} filings per 1,000 adults relative to areas with
the fewest; {signed(prov['estimate'], 2)} after controlling for province, and {signed(provw['estimate'], 2)} when also weighted by population.
{timing}. These are associations, not the effect of rate hikes.

**Can public data point to the hot spots?** Partly. The model's AUC is {auc['gradient_boosting']} when it has seen other areas in
the same province, and {held_txt} in provinces it has not seen. It has not been tested on a later
period. Use it to decide where to look first, not to forecast or to price loans.

**What a lender could do with this**
1. Track the FSA-level insolvency trend as one watch-list signal for unsecured and HELOC portfolios.
2. Compare high-mortgage FSAs with the bank's own renewal calendar to see whether renewals line up with the rise.
3. Re-run as OSB publishes new months, and test the model on those months before relying on it.

**Caveats.** Area-level, not borrower-level. Population is fixed at 2021, so the rates below are overstated
for areas that have grown quickly; check current population before acting on any single FSA.

| Largest rises by FSA | Province | Rate {base} | Rate latest | Change |
|---|---|---|---|---|
""" + "\n".join(f"| {t['fsa']} | {t['province']} | {t['rate_base']:.2f} | {t['rate_latest']:.2f} | {t['rate_change']:+.2f} |"
                for t in r["top10"]) + "\n"
    (config.REPORTS / "one_pager.md").write_text(one_pager)

    lo, hi = sorted((prov["estimate"], provw["estimate"]))
    bullets = f"""# Resume bullets (check every number against reports/results.json before using)

- Built an end-to-end pipeline (Python, DuckDB SQL) that cleans and joins monthly insolvency filings for
  {r['n_fsa']:,} Canadian postal areas ({w['baseline'][:4]}–{w['latest'][-7:-3]}) with 2021 Census and Bank of Canada data; every
  source sheet with a total is reconciled to it.
- Compared high- and low-mortgage areas with a difference-in-differences design: high-mortgage areas were associated
  with a change in insolvencies of {signed(raw['estimate'], 2)} per 1,000 adults relative to low-mortgage areas, and {signed(lo, 2)} to {signed(hi, 2)}
  after controlling for province.
- Trained a model that ranks postal areas by likelihood of a top-20% rise in insolvencies (cross-validated AUC
  {auc['gradient_boosting']}; {held_txt} on provinces held out of training), and wrote a one-page brief for a credit risk audience.
"""
    (config.REPORTS / "resume_bullets.md").write_text(bullets)
    print("  wrote reports/findings.md, reports/one_pager.md, reports/resume_bullets.md")


if __name__ == "__main__":
    main()
