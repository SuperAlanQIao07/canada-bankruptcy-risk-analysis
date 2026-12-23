"""Project-wide settings: data sources, study periods and census variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Outputs go under the repo by default. Tests point this at a temp folder so the
# synthetic test data never mixes with the real data.
WORK = Path(os.environ.get("PROJECT_WORK_DIR", ROOT))
RAW = WORK / "data" / "raw"
INTERIM = WORK / "data" / "interim"
PROCESSED = WORK / "data" / "processed"
FIGURES = WORK / "figures"
REPORTS = WORK / "reports"

# ---------------------------------------------------------------------------
# 1. Office of the Superintendent of Bankruptcy (OSB): monthly insolvencies by FSA.
#    Listed on the Open Government Portal, dataset 34e547e9-8e2f-472c-829b-c3c9d2396555
#    https://open.canada.ca/data/en/dataset/34e547e9-8e2f-472c-829b-c3c9d2396555
#    The 2026 file name changes every month; if its link fails, copy the newest
#    link from that page.
# ---------------------------------------------------------------------------
OSB_FILES = {
    2019: "https://www.ic.gc.ca/eic/site/bsf-osb.nsf/vwapj/FSA_RTA_Monthly_Mensuel_2019.xls/$file/FSA_RTA_Monthly_Mensuel_2019.xls",
    2020: "https://www.ic.gc.ca/eic/site/bsf-osb.nsf/vwapj/FSA_RTA_Monthly_Mensuel_2020.xls/$file/FSA_RTA_Monthly_Mensuel_2020.xls",
    2021: "https://www.ic.gc.ca/eic/site/bsf-osb.nsf/vwapj/FSA_RTA_Monthly_Mensuel_2021.xlsx/$file/FSA_RTA_Monthly_Mensuel_2021.xlsx",
    2022: "https://ised-isde.canada.ca/site/office-superintendent-bankruptcy/sites/default/files/attachments/2023/FSA_RTA_Monthly-Mensuel_2022.xlsx",
    2023: "https://ised-isde.canada.ca/site/office-superintendent-bankruptcy/sites/default/files/documents/fsa_rta_monthly_mensuel_2023_dec_2023.xlsx",
    2024: "https://ised-isde.canada.ca/site/office-superintendent-bankruptcy/sites/default/files/documents/fsa_rta_monthly_mensuel_december-2024.xlsx",
    2025: "https://ised-isde.canada.ca/site/office-superintendent-bankruptcy/sites/default/files/documents/fsa_rta_monthly_mensuel_dec_2025.xlsx",
    2026: "https://ised-isde.canada.ca/site/office-superintendent-bankruptcy/sites/default/files/documents/fsa_rta_monthly_mensuel-october-2026.xlsx",
}

# ---------------------------------------------------------------------------
# 2. Statistics Canada, Census Profile 2021, Forward Sortation Areas (98-401-X2021013).
#    Product page: https://www150.statcan.gc.ca/n1/en/catalogue/98-401-X2021013
# ---------------------------------------------------------------------------
CENSUS_URL = ("https://www12.statcan.gc.ca/census-recensement/2021/dp-pd/prof/details/"
              "download-telecharger/comp/GetFile.cfm?Lang=E&FILETYPE=CSV&GEONO=013")   # browser only
CENSUS_API = "https://api.statcan.gc.ca/census-recensement/profile/sdmx/rest"   # used by src/download.py

# 3. StatCan 2021 FSA cartographic boundary file (92-179-X2021001), for the maps.
FSA_BOUNDARY_URL = ("https://www12.statcan.gc.ca/census-recensement/2021/geo/sip-pis/"
                    "boundary-limites/files-fichiers/lfsa000b21a_e.zip")   # browser only
FSA_BOUNDARY_API = ("https://geo.statcan.gc.ca/geo_wa/rest/services/2021/"
                    "Cartographic_boundary_files/MapServer/14")

# Postal areas get no population estimate after the census, so src/parse_population.py updates the
# 2021 count with the growth of the municipalities each area lies in.
# StatCan Web Data Service: https://www.statcan.gc.ca/en/developers/wds
WDS_API = "https://www150.statcan.gc.ca/t1/wds/rest"
POP_TABLES = {"province": 17100005, "cd": 17100152, "csd": 17100155}   # July 1 estimates, 2021 boundaries
CSD_BOUNDARY_API = ("https://geo.statcan.gc.ca/geo_wa/rest/services/2021/"
                    "Cartographic_boundary_files/MapServer/9")
UNEMPLOYMENT_TABLE = 14100287   # Labour Force Survey, monthly, seasonally adjusted

# 4. Bank of Canada Valet API: target for the overnight rate (policy rate).
BOC_POLICY_RATE_URL = "https://www.bankofcanada.ca/valet/observations/V39079/csv"

# ---------------------------------------------------------------------------
# Study design
# ---------------------------------------------------------------------------
BASELINE_YEAR = 2019            # last full year before COVID relief distorted filings
HIKE_START = "2022-03-01"       # first Bank of Canada hike of the cycle
MIN_ADULT_POP = 2000            # drop FSAs too small for a stable rate
QUANTILES = 5

# Census variables: output column -> exact CHARACTERISTIC_NAME (first match is used).
# Run `python -m src.parse_census --inspect` after downloading to confirm every name matches.
CENSUS_VARS = {
    "pop_total": "Total - Age groups of the population - 100% data",
    "pop_0_14": "0 to 14 years",
    "median_age": "Median age of the population",
    "hh_income_median": "Median total income of household in 2020 ($)",
    "low_income_pct": "Prevalence of low income based on the Low-income measure, after tax (LIM-AT) (%)",
    "unemployment_rate": "Unemployment rate",
    "hh_tenure_total": "Total - Private households by tenure - 25% sample data",
    "hh_renter": "Renter",
    "owner_mortgage_pct": "% of owner households with a mortgage",
    "owner_burden30_pct": "% of owner households spending 30% or more of its income on shelter costs",
    "tenant_burden30_pct": "% of tenant households spending 30% or more of its income on shelter costs",
    "owner_shelter_cost_median": "Median monthly shelter costs for owned dwellings ($)",
    "dwelling_value_median": "Median value of dwellings ($)",
    "immig_total": "Total - Immigrant status and period of immigration for the population in private households - 25% sample data",
    "immigrants": "Immigrants",
    "homes_total": "Total - Occupied private dwellings by period of construction - 25% sample data",
    "homes_new": "2016 to 2021",
}

# Features used in the driver regression and the early-warning model.
FEATURES = [
    "owner_mortgage_pct", "owner_burden30_pct", "tenant_burden30_pct", "renter_pct",
    "hh_income_median", "low_income_pct", "unemployment_rate", "dwelling_value_median",
    "median_age", "immigrant_pct", "new_homes_pct",
]

SGC_PROVINCE = {
    "10": "NL", "11": "PE", "12": "NS", "13": "NB", "24": "QC", "35": "ON", "46": "MB", "47": "SK",
    "48": "AB", "59": "BC", "60": "YT", "61": "NT/NU", "62": "NT/NU",
}

FSA_PROVINCE = {
    "A": "NL", "B": "NS", "C": "PE", "E": "NB", "G": "QC", "H": "QC", "J": "QC",
    "K": "ON", "L": "ON", "M": "ON", "N": "ON", "P": "ON", "R": "MB", "S": "SK",
    "T": "AB", "V": "BC", "X": "NT/NU", "Y": "YT",
}
