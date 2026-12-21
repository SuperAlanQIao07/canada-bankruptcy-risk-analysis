# Where consumer insolvencies have risen since 2019
*One-page summary for a retail credit risk audience. Data: OSB insolvency filings by FSA, 2021 Census, Bank of Canada.*

**Bottom line.** Consumer insolvency filings are 6.3% above their 2019 level (2025-11..2026-10), but the
national figure hides a split between provinces. Up: BC +45.3%, MB +32.8%, ON +26.2%, AB +13.3%, SK +5.6%. Down: NS -27.4%, NB -26.9%, NL -23.2%, QC -18.5%, PE -14.1%.
The rate rose in 54.8% of 1,545 neighbourhoods.

**What goes with a larger rise.** Per 1 SD, within provinces: Median age -0.22 (p < 0.001); Immigrants (%) +0.20 (p = 0.002); Median dwelling value ($) -0.19 (p = 0.001).
Areas with the most mortgaged owners changed by +0.52 filings per 1,000 adults relative to areas with
the fewest; +0.36 after controlling for province, and +0.24 when also weighted by population.
The gap is statistically clear only from 2024 on; the Bank of Canada's first cut after the peak was 2024-06. These are associations, not the effect of rate hikes.

**Can public data point to the hot spots?** Partly. The model's AUC is 0.804 when it has seen other areas in
the same province, and 0.605 to 0.881 in provinces it has not seen. It has not been tested on a later
period. Use it to decide where to look first, not to forecast or to price loans.

**What a lender could do with this**
1. Track the FSA-level insolvency trend as one watch-list signal for unsecured and HELOC portfolios.
2. Compare high-mortgage FSAs with the bank's own renewal calendar to see whether renewals line up with the rise.
3. Re-run as OSB publishes new months, and test the model on those months before relying on it.

**Caveats.** Area-level, not borrower-level. Population is fixed at 2021, so the rates below are overstated
for areas that have grown quickly; check current population before acting on any single FSA.

| Largest rises by FSA | Province | Rate 2019 | Rate latest | Change |
|---|---|---|---|---|
| L1L | ON | 4.48 | 14.27 | +9.79 |
| L9E | ON | 1.88 | 11.43 | +9.55 |
| T3N | AB | 5.84 | 13.51 | +7.67 |
| N6M | ON | 2.41 | 9.20 | +6.79 |
| L1X | ON | 3.24 | 9.73 | +6.49 |
| K1X | ON | 1.98 | 8.19 | +6.21 |
| L3B | ON | 4.86 | 10.91 | +6.05 |
| N3E | ON | 3.43 | 9.31 | +5.88 |
| N6L | ON | 2.50 | 8.26 | +5.76 |
| L4K | ON | 2.10 | 7.56 | +5.46 |
