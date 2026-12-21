# Findings

Baseline window: **2019-01..2019-12**. Latest window: **2025-11..2026-10**. Unit: consumer insolvencies
(bankruptcies + consumer proposals) per 1,000 residents aged 15+, using 2021 census population.
1,545 FSAs with at least 2,000 adults.

1. **National level.** Consumer filings in these FSAs went from 136,459 in 2019 to
   145,107 in the latest 12 months (+6.3%). Consumer proposals went from
   60.4% to 77.9% of filings.
2. **Provinces moved in different directions.** The rate rose in 54.8% of FSAs. Filings up: BC +45.3%, MB +32.8%, ON +26.2%, AB +13.3%, SK +5.6%.
   Filings down: NS -27.4%, NB -26.9%, NL -23.2%, QC -18.5%, PE -14.1%. Left out because the counts are small: YT (30 to 68 filings), NT/NU (75 to 92 filings).
   Full table: `reports/tables/province_change.csv`.
3. **Largest rises by FSA.** L1L (ON), L9E (ON), T3N (AB), N6M (ON), L1X (ON) (`reports/tables/top20_fsa_rate_change.csv`). Read this list with
   care: population is fixed at 2021, so an FSA that has added many residents since then shows a higher
   rate even if risk per person did not change. The ranking is not corrected for this.
4. **Mortgage exposure is associated with a larger rise.** Between 2019 and 2023+, the change in the
   rate was +0.52 per 1,000 adults in the fifth of FSAs with the most mortgaged owners, relative
   to the fifth with the fewest. It stays statistically clear, but the size depends on the specification.

   | Specification | Difference per 1,000 adults | SE | p |
   |---|---|---|---|
   | No controls | +0.52 | 0.14 | < 0.001 |
   | Province controls | +0.36 | 0.11 | < 0.001 |
   | Province controls, population-weighted | +0.24 | 0.09 | 0.005 |

   The gap is statistically clear only from 2024 on; the Bank of Canada's first cut after the peak was 2024-06. 2019 is the only normal pre-hike year in the data, so whether the two groups were already
   on the same path cannot be tested. This is an association, not an estimate of the effect of rate hikes.
   Year by year: `figures/05_event_study.png`.
5. **Census traits that go with a larger rise (R² = 0.495, province controls included).** Strongest
   associations, per 1 SD: Median age -0.22 (p < 0.001); Immigrants (%) +0.20 (p = 0.002); Median dwelling value ($) -0.19 (p = 0.001).
6. **Ranking hot spots.** From 2021 census traits and the 2019 rate, a gradient-boosting model picks out
   the FSAs in the top 20% of increases with cross-validated AUC 0.804 (logistic regression:
   0.801). In provinces it was not trained on, AUC ranges from 0.605 to 0.881 (NS 0.605, ON 0.631, NL 0.661, BC 0.685, QC 0.726, NB 0.756, AB 0.779, MB 0.78, SK 0.881).
   It has not been tested on a later period, so it is not evidence of forecasting ability.

## Limits

- Census traits and population are held at 2021. Rates in fast-growing FSAs are overstated in later years,
  possibly by a lot.
- Filings are counted where the debtor lived when filing; this is not a loan-level default rate.
- The mortgage comparison is between groups that also differ in age, income and how urban they are.
- 2020-2021 are shown but left out of the pooled comparison because COVID support programs pushed filings
  down everywhere.
