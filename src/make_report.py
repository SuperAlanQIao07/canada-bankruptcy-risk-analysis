"""Write the research report (reports/report.pdf) and private resume bullets from reports/results.json.

Every number comes from results.json, so re-running the pipeline on new data refreshes them. The argument
does not refresh: `argument_holds` prints a warning when the data no longer support the wording.
"""
import datetime as dt
import json
import os
import shutil
import subprocess
from pathlib import Path

from . import config

QUESTION = "Where in Canada are more people unable to repay their debts?"
NAMES = {"BC": "British Columbia", "AB": "Alberta", "SK": "Saskatchewan", "MB": "Manitoba", "ON": "Ontario", "QC": "Quebec",
         "NB": "New Brunswick", "NS": "Nova Scotia", "PE": "Prince Edward Island", "NL": "Newfoundland and Labrador"}
CHROME = [os.environ.get("CHROME", ""), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
          str(Path.home() / "Desktop/Google Chrome.app/Contents/MacOS/Google Chrome"),
          shutil.which("google-chrome") or "", shutil.which("chromium") or ""]

CSS = """
@page{size:Letter;margin:17mm 18mm 18mm;@bottom-left{content:"Alan Qiao | Household credit research | See disclosures on the last page";font:7.5pt Helvetica,Arial;color:#5d6b75}@bottom-right{content:counter(page) " / " counter(pages);font:7.5pt Helvetica,Arial;color:#5d6b75}}
*{box-sizing:border-box}body{margin:0;font:9.7pt/1.47 Georgia,'Times New Roman',serif;color:#1b2730}
h1,h2,h3,th,.k,.mast,.src,.ex,.side,td,.box{font-family:Helvetica,Arial,sans-serif}
.mast{display:flex;justify-content:space-between;background:#0b3444;color:#fff;padding:7px 11px;font-size:8.6pt}
h1{font-size:23pt;line-height:1.1;margin:15px 0 6px;color:#0b3444;letter-spacing:-.01em}.deck{font-size:12.2pt;line-height:1.38;color:#33464f;margin:0 0 13px}
h2{font-size:12.6pt;line-height:1.22;color:#0b3444;margin:17px 0 5px;break-after:avoid}p{margin:0 0 7.5px;orphans:3;widows:3}
.front{display:grid;grid-template-columns:1fr 57mm;gap:8mm}.box{background:#eef4f5;padding:9px 13px 7px;margin-bottom:11px;font-size:9.2pt;line-height:1.42}.box b.t{display:block;font-size:10pt;color:#0b3444;margin-bottom:4px}.box ul{margin:0;padding-left:14px}.box li{margin-bottom:5px}
.side{font-size:8.3pt;line-height:1.38}.side h3{font-size:9pt;color:#0b3444;margin:0 0 4px;border-bottom:1.5px solid #0b3444;padding-bottom:3px}.side h3:not(:first-child){margin-top:13px}.side p{margin:0 0 4px}
table{border-collapse:collapse;width:100%;font-size:8.3pt;line-height:1.3;font-variant-numeric:tabular-nums}th{text-align:right;font-weight:600;color:#43545d;border-bottom:1px solid #0b3444;padding:3px 4px;vertical-align:bottom}td{text-align:right;padding:3px 4px;border-bottom:.5px solid #d5dee1}th:first-child,td:first-child{text-align:left;padding-left:0}tr.sum td{font-weight:700}
.refs th,.refs td{text-align:left;vertical-align:top}.refs a{color:#0b5c7a}.refs td:last-child{white-space:nowrap}
figure{margin:9px 0 12px;break-inside:avoid}.ex{font-size:9.3pt;font-weight:700;color:#0b3444;border-top:1.5px solid #0b3444;padding-top:4px;margin-bottom:5px}.src{font-size:7.4pt;line-height:1.35;color:#5d6b75;margin-top:4px}figure img{display:block;width:100%}
ol,ul{margin:0 0 8px;padding-left:17px}li{margin-bottom:4px}.fine{font-size:8pt;line-height:1.42;color:#3d4a52}
"""


SOURCES = [   # publisher and dataset, link, what it is used for, period covered
    ("Office of the Superintendent of Bankruptcy, insolvency filings by postal area", "https://open.canada.ca/data/en/dataset/34e547e9-8e2f-472c-829b-c3c9d2396555", "Bankruptcies and consumer proposals", "Jan 2019 – Oct 2026, monthly"),
    ("Statistics Canada, 2021 Census Profile (98-401-X2021013)", "https://www150.statcan.gc.ca/n1/en/catalogue/98-401-X2021013", "Adults, mortgages, income, new homes and other traits by postal area", "2021"),
    ("Statistics Canada, population estimates, provinces (17-10-0005)", "https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1710000501", "Rates by province and for Canada", "To July 2026"),
    ("Statistics Canada, population estimates, census divisions (17-10-0152)", "https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1710015201", "Adult share when updating postal areas", "To July 2025"),
    ("Statistics Canada, population estimates, municipalities (17-10-0155)", "https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1710015501", "Growth when updating postal areas", "To July 2025"),
    ("Statistics Canada, Labour Force Survey (14-10-0287)", "https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1410028701", "Unemployment rate by province", "Jan 2019 – Oct 2026, monthly"),
    ("Statistics Canada, postal area boundaries (92-179-X2021001)", "https://www150.statcan.gc.ca/n1/en/catalogue/92-179-X2021001", "Maps", "2021"),
    ("Bank of Canada, target overnight rate (V39079)", "https://www.bankofcanada.ca/valet/observations/V39079/csv", "Policy rate in Exhibit 1", "Jan 2019 – Oct 2026"),
]


def pct(x, d=0):
    return f"{x:+.{d}f}%".replace("-", "−")


def num(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def pval(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.1 else f"p = {p:.3f}"


def argument_holds(r: dict, prov: dict) -> None:
    c = r["did"]["checks"]
    a = r["early_warning"]["next_year_test"]["auc"]
    tests = {
        "filings up but rate down": r["national"]["pct_change"] > 0 > r["national"]["rate_pct_change"],
        "only BC, MB and ON up": {p for p, v in prov.items() if v["rate_pct_change"] > 0} == {"BC", "MB", "ON"},
        "no higher rise in high-mortgage areas after controls": c[1]["p"] > 0.05 and not (c[3]["estimate"] > 0 and c[3]["p"] < 0.05),
        "model barely beats 'last year's fallers'": 0 < a["logistic"] - a["rule_last_year_fall"] < 0.08,
        "hot spots are new suburbs": sum(t["new_homes_pct"] > 2 * r["median_new_homes_pct"] for t in r["top10"]) >= 8,
    }
    for name, ok in tests.items():
        if not ok:
            print(f"  WARNING: the data no longer support '{name}'. Rewrite that part of the report.")


def exhibit(n: int, title: str, body: str, source: str) -> str:
    return f'<figure><div class="ex">Exhibit {n}. {title}</div>{body}<div class="src">Source: {source}</div></figure>'


def build_html(r: dict, prov: dict) -> str:
    nat, did, ew, tor = r["national"], r["did"], r["early_warning"], r["toronto"]
    c, froz, last = did["checks"], did["checks_population_frozen_2021"], did["checks_latest_12m"]
    lv, a, nxt = did["levels"], ew["cv_auc"], ew["next_year_test"]["auc"]
    held = ew["province_holdout_auc"].values()
    img = lambda f, w="100%": f'<img src="{(config.FIGURES / f).resolve().as_uri()}" style="width:{w}" alt="">'  # noqa: E731
    P = lambda k: prov[k]  # noqa: E731
    latest = "November 2025 to October 2026"
    osb, pop = "Office of the Superintendent of Bankruptcy (OSB)", "Statistics Canada population estimates"
    rows = "".join(
        f"<tr><td>{NAMES[k]}</td><td>{v['rate_base']:.2f}</td><td>{v['rate_latest']:.2f}</td><td>{num(v['bankruptcy_rate_latest'] - v['bankruptcy_rate_base'])}</td>"
        f"<td>{num(v['proposal_rate_latest'] - v['proposal_rate_base'])}</td><td>{v['unemployment_base']:.1f}% → {v['unemployment_latest']:.1f}%</td></tr>" for k, v in prov.items())
    top = r["top10"]
    refs = "".join(f'<tr><td><a href="{u}">{n}</a></td><td>{use}</td><td>{period}</td></tr>' for n, u, use, period in SOURCES)
    new = sum(t["new_homes_pct"] > 2 * r["median_new_homes_pct"] for t in top)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{QUESTION}</title><style>{CSS}</style>
<div class="mast"><b>HOUSEHOLD CREDIT RESEARCH</b><span>Canada | {dt.date.today():%B %-d, %Y}</span></div>
<h1>{QUESTION}</h1>
<p class="deck">Insolvency filings are {nat['pct_change']:.0f}% above their 2019 level. Per adult, they are {abs(nat['rate_pct_change']):.0f}% below it. The strain is concentrated in three provinces, and mortgages are not a good guide to where.</p>
<div class="front"><div>
<div class="box"><b class="t">Key takeaways</b><ul>
<li><b>Canada as a whole is not worse than before COVID.</b> Filings rose from {nat['filings_baseline_year']:,} to {nat['filings_latest_12m']:,} a year, but the adult population grew faster. The rate went from {nat['rate_base']:.2f} to {nat['rate_latest']:.2f} per 1,000 adults.</li>
<li><b>Three provinces are worse:</b> British Columbia ({pct(P('BC')['rate_pct_change'])}), Manitoba ({pct(P('MB')['rate_pct_change'])}) and Ontario ({pct(P('ON')['rate_pct_change'])}). The other seven are below 2019.</li>
<li><b>High-mortgage neighbourhoods did not clearly fare worse.</b> They started {lv['base']['high_vs_average_pct']:.0f}% above the average rate and are now {lv['latest']['high_vs_average_pct']:.0f}% above it. That small widening disappears once new housing is taken into account.</li>
<li><b>Public data only roughly point to next year’s trouble spots.</b> Our best model barely beats a simple rule. It can guide where to look, not whom to lend to.</li></ul></div>
<h2>Why we asked</h2>
<p>About one adult in {1000 / nat['rate_latest']:.0f} files for insolvency each year in Canada. Each filing means a household has told the government it cannot repay what it owes, and that a lender will lose money.</p>
<p>Two stories are easy to believe. One is that more filings mean Canadians are in deeper trouble. The other is that the Bank of Canada’s 2022–2023 rate increases must have hit mortgaged neighbourhoods hardest. A lender acting on either one would tighten in particular places. We tested both with every consumer filing since 2019, by postal area.</p>
</div><div class="side">
<h3>Key figures</h3><table><tr><th>Per 1,000 adults</th><th>2019</th><th>Latest</th><th>Change</th></tr>
<tr class="sum"><td>Canada</td><td>{nat['rate_base']:.2f}</td><td>{nat['rate_latest']:.2f}</td><td>{pct(nat['rate_pct_change'])}</td></tr>
{''.join(f"<tr><td>{NAMES[k].replace('Newfoundland and Labrador', 'Nfld. and Labrador').replace('Prince Edward Island', 'P.E.I.')}</td><td>{v['rate_base']:.2f}</td><td>{v['rate_latest']:.2f}</td><td>{pct(v['rate_pct_change'])}</td></tr>" for k, v in prov.items())}</table>
<p style="margin-top:5px">Latest: {latest}.</p>
<h3>What counts as a filing</h3><p><b>Bankruptcy:</b> assets are given up and most debts are cleared.</p><p><b>Consumer proposal:</b> a legal deal to repay part of the debt. It is now {nat['proposal_share_latest']:.0f}% of filings, up from {nat['proposal_share_baseline']:.0f}% in 2019.</p>
<h3>Data</h3><p>OSB, Statistics Canada, Bank of Canada. Full list on the last page.</p>
<h3>Author</h3><p>Alan Qiao<br>Independent research<br>alanqiao.com</p>
</div></div>

<h2>1. More filings, but not more risk per person</h2>
<p>The count of filings answers the wrong question. Canada has far more adults than in 2019, so it would have more filings even if nobody’s finances had changed. Dividing by the population of the day turns a {nat['pct_change']:.1f}% rise into a {abs(nat['rate_pct_change']):.1f}% fall.</p>
<p>The direction still deserves attention. The rate dropped during COVID, when support payments kept households afloat, and has climbed every year since 2021.</p>
{exhibit(1, "The rate is climbing back, but has not passed its 2019 level", img('01_national_trend.png', '88%'), f"{osb}; {pop}; Bank of Canada. Annualised three-month average.")}
<h2>2. Three provinces are worse off. Seven are not.</h2>
<p>British Columbia, Manitoba and Ontario are above 2019; the rate also rose in most of their postal areas. Alberta and Saskatchewan look worse if you count filings, but their populations grew faster than their filings did.</p>
{exhibit(2, "Change in the insolvency rate, 2019 to the latest 12 months", img('02_provinces.png', '86%'), f"{osb}; {pop}. Rates per 1,000 residents aged 15+. Territories are left out because their counts are small.")}
<h2>3. Mortgages are not the explanation</h2>
<p>We compared the fifth of postal areas with the most mortgaged homeowners to the fifth with the fewest. With population frozen at the 2021 census, high-mortgage areas appear to have a clearly larger rise: {num(froz[0]['estimate'])} filings per 1,000 adults, or {froz[0]['pct_of_average']:.0f}% of the 2019 average rate of {lv['base']['average']:.2f}.</p>
<p>The gap does not survive closer checks. Updating the population cuts it to {num(c[0]['estimate'])}, and comparing areas within the same province to {num(c[1]['estimate'])}. High-mortgage areas also tend to be new suburbs that filled up after the census. Allowing for the share of new homes turns the gap to {num(c[3]['estimate'])}: if anything, a slightly smaller rise.</p>
{exhibit(3, "The mortgage gap shrinks, then reverses, as the comparison gets fairer", img('04_mortgage_gap.png', '82%'), f"{osb}; 2021 Census; {pop}. 2019 vs 2023 onward, {c[0]['n_fsa']} postal areas. Grey: not statistically different from zero.")}
<p>One result keeps the question open. In the latest 12 months alone, the gap within provinces is {num(last[1]['estimate'])} ({pval(last[1]['p'])}). It also fades once new homes are counted ({num(last[3]['estimate'])}, {pval(last[3]['p'])}), but it is the number to watch as more mortgages renew.</p>
<h2>4. The “hot spots” are mostly new suburbs</h2>
<p>Of the ten postal areas with the largest rises, {"all" if new == len(top) else new} have at least twice the typical share of homes built from 2016 to 2021. In the top one, {top[0]['fsa']} in Milton, Ontario, {top[0]['new_homes_pct']:.0f}% of homes were that new. People kept moving in after the census, and no source counts them by postal area, so part of the apparent rise is simply more residents.</p>
<p>Established neighbourhoods give a cleaner signal. In Toronto the rate rose {tor['rate_pct_change']:.0f}%, from {tor['rate_base']:.2f} to {tor['rate_latest']:.2f}, and {tor['n_up']} of {tor['n_fsa']} postal areas are up. The larger rises cluster in the north-west of the city, with a small pocket downtown.</p>
{exhibit(4, "Toronto: more areas are up than down, and the north-west stands out", img('07_map_toronto.png', '50%'), f"{osb}; 2021 Census; {pop}. Change in filings per 1,000 adults, 2019 vs latest 12 months; red is a rise, blue a fall. Labels mark the three largest rises; the downtown one (M5C) has few residents.")}
<h2>5. Why did Quebec and Atlantic Canada improve?</h2>
<p><b>What the data show.</b> The fall is almost entirely in bankruptcies. In Quebec the bankruptcy rate fell by {abs(P('QC')['bankruptcy_rate_latest'] - P('QC')['bankruptcy_rate_base']):.2f} per 1,000 adults, while proposals barely moved ({num(P('QC')['proposal_rate_latest'] - P('QC')['proposal_rate_base'])}). Bankruptcies fell everywhere, but in Ontario, Manitoba and British Columbia a jump in proposals more than cancelled that out. Quebec and the Atlantic provinces also had the highest rates in 2019, so they had the most room to fall.</p>
<p><b>What remains a hypothesis.</b> Unemployment fell in all four Atlantic provinces and rose in Ontario and British Columbia, which fits. It does not explain Quebec, where it rose. Cheaper housing may have left households there with smaller debts when rates went up. We have not tested that; it would need debt and mortgage-payment data by province.</p>
{exhibit(5, "Bankruptcies fell everywhere; proposals decide who is up and who is down", f'<table><tr><th>Province</th><th>Rate 2019</th><th>Rate latest</th><th>Change in bankruptcies</th><th>Change in proposals</th><th>Unemployment, 2019 → latest</th></tr>{rows}</table>', f"{osb}; {pop}; Labour Force Survey. Rates and changes per 1,000 adults. Unemployment is the average over the same months.")}
<h2>6. Can trouble be seen coming?</h2>
<p>Only partly. We trained two models, logistic regression and gradient-boosted trees, on 2021 census traits and past insolvency rates. The most useful inputs were the starting insolvency rate, household income, the share of owners with a mortgage and the share of new homes. The score is AUC: 0.5 is a coin flip, 1.0 is a perfect ranking.</p>
{exhibit(6, "The models beat simple rules in hindsight, but only just when looking ahead", f'''<table><tr><th>Ranking method</th><th>Explain 2019 → latest</th><th>Predict the next year</th></tr>
<tr class="sum"><td>Logistic regression</td><td>{a['logistic']:.2f}</td><td>{nxt['logistic']:.2f}</td></tr><tr><td>Gradient-boosted trees</td><td>{a['gradient_boosting']:.2f}</td><td>{nxt['gradient_boosting']:.2f}</td></tr>
<tr><td>Simple rule: areas that rose most last year</td><td>{ew['simple_rule_auc']['last_year_rise']:.2f}</td><td>{nxt['rule_last_year_rise']:.2f}</td></tr><tr><td>Simple rule: areas that fell most last year</td><td>–</td><td>{nxt['rule_last_year_fall']:.2f}</td></tr></table>''',
f"author’s calculations, {ew['n']:,} postal areas. Target: the 20% of areas with the largest rise. First column: five-fold cross-validation; last year’s rise is part of the outcome there, so that rule has a head start. Second column: trained on rises to October 2025, tested on rises to October 2026.")}
<p>The second column is the honest test. Last year’s biggest risers were <i>less</i> likely than average to rise again, probably because one-year swings in small areas are largely noise that reverses. Simply betting on last year’s fallers scores {nxt['rule_last_year_fall']:.2f}, close to our best model’s {nxt['logistic']:.2f}. In provinces the tree model had never seen, its hindsight score ranged from {min(held):.2f} to {max(held):.2f}.</p>
<h2>7. What a lender could do with this</h2>
<ul><li><b>Watch by province first.</b> British Columbia, Manitoba and Ontario are where rates are above 2019. That supports earlier contact with stretched customers and closer review of unsecured and home-equity limits there.</li>
<li><b>Do not tighten on mortgage share alone.</b> At area level it is not a reliable sign of a larger rise. Use the borrower’s own renewal date and payment change instead.</li>
<li><b>Correct for growth before flagging a suburb.</b> Divide by current customers or residents, not by the last census.</li>
<li><b>Do not chase last year’s spike.</b> Use two or more years of data before moving an area onto a watch list.</li>
<li><b>Keep postal codes out of individual approvals.</b> Area averages say little about one applicant and can stand in for traits such as immigrant status. They belong in portfolio monitoring.</li></ul>
<h2>8. What would change our view</h2>
<ul><li>The mortgage gap staying positive for another year after allowing for new housing.</li><li>The national rate passing {nat['rate_base']:.2f}, its 2019 level. At the current pace that is possible within a year or two.</li><li>Population estimates by postal area, which would show how much of the suburban rise is real.</li></ul>

<h2>Data sources</h2>
<table class="refs"><tr><th>Source (linked)</th><th>Used for</th><th>Period used</th></tr>{refs}</table>
<p class="src">All sources are public. Population by postal area after 2021 is the author’s estimate, not an official figure.</p>
<h2>Method and limits</h2><div class="fine">
<p><b>Definitions.</b> A postal area is a forward sortation area, the first three characters of a postal code. “Adults” means residents aged 15 and over, the age break available by postal area. Using 18 and over moves each province’s change by about one point or less.</p>
<p><b>Population.</b> Provincial and national rates use official estimates to July 2026. Postal areas have none after the census, so each area’s 2021 count grows at the pace of the municipalities it covers (estimates to July 2025), then at its province’s pace. Growth inside a municipality is assumed even, which understates new suburbs.</p>
<p><b>Mortgage comparison.</b> Difference-in-differences between the top and bottom fifth of postal areas by share of owners with a mortgage, 2019 vs 2023 onward, leaving out 2020–2022. {r['n_fsa']:,} areas with at least {config.MIN_ADULT_POP:,} adults are in the panel. 2019 is the only normal year before the rate increases, so we cannot check whether the groups were already on different paths. Results are associations, not effects.</p>
<p><b>Limits.</b> Filings are counted where the debtor lives; they are not loan defaults. Small areas swing on a few filings. OSB may revise recent months.</p>
<p><b>Disclosures.</b> Independent personal research from public data. It is not affiliated with or endorsed by any employer, lender or government agency, and it is not investment, credit or legal advice. Code and tables: github.com/SuperAlanQIao07/canada-bankruptcy-risk-analysis</p></div></html>"""


def to_pdf(source: Path, target: Path) -> bool:
    chrome = next((c for c in CHROME if c and Path(c).exists()), None)
    if not chrome:
        print("  no Chrome found: open", source, "in a browser and print it to PDF")
        return False
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={target}", source.as_uri()],
                   check=True, capture_output=True, timeout=60)
    return True


def main() -> None:
    r = json.loads((config.REPORTS / "results.json").read_text())
    prov = {p["province"]: p for p in r["province"] if p["province"] in NAMES}
    argument_holds(r, prov)
    page = config.PROCESSED / "report.html"
    page.write_text(build_html(r, prov))
    if os.environ.get("SKIP_PDF") != "1" and to_pdf(page.resolve(), (config.REPORTS / "report.pdf").resolve()):
        print("  wrote reports/report.pdf")

    c, a, nxt = r["did"]["checks"], r["early_warning"]["cv_auc"], r["early_warning"]["next_year_test"]["auc"]
    (config.REPORTS / "resume_bullets.md").write_text(f"""# Resume bullets (check every number against reports/results.json before using)

- Built a Python and DuckDB SQL pipeline joining monthly insolvency filings for {r['n_fsa']:,} Canadian postal areas with census,
  population, labour and interest-rate data; showed that filings rose {r['national']['pct_change']}% from 2019 while the rate per adult fell {abs(r['national']['rate_pct_change'])}%.
- Tested whether high-mortgage areas saw a larger rise (difference-in-differences): the apparent gap of
  {r['did']['checks_population_frozen_2021'][0]['estimate']:+.2f} per 1,000 adults fell to {c[1]['estimate']:+.2f} after updating population and comparing within provinces.
- Trained models to rank areas by rise in insolvencies (cross-validated AUC {a['logistic']:.2f}), then tested them on a later year (AUC {nxt['logistic']:.2f}
  vs {nxt['rule_last_year_fall']:.2f} for a simple rule), and wrote a research report for a credit-risk audience.
""")


if __name__ == "__main__":
    main()
