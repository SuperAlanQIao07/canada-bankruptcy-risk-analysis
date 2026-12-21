"""Parse the OSB monthly-by-FSA workbooks into one tidy table.

Output: data/interim/osb_monthly.parquet with one row per FSA and month:
    fsa, year, month, consumer_bankruptcies, consumer_proposals,
    business_bankruptcies, business_proposals

The OSB has changed its workbook layout over the years (.xls vs .xlsx, bilingual
headers), so the parser does not hard-code column positions. It finds the header
row by looking for an FSA column, then maps columns by keywords in English or
French. It handles four shapes:

  A. long:   one row per FSA x month, one column per insolvency type
  B. sheets: one sheet per month (month taken from the sheet name)
  C. wide:   one row per FSA x insolvency type, one column per month
  D. titled: one sheet per province and month, month and year in a title row above
             the table ("January 2019"). This is what the real 2019-2026 files use.
             Repeated rows for an FSA are added up, and every sheet is checked against
             its own "Total" row.

Everything it decides is written to data/interim/osb_parse_log.md. If a file
cannot be mapped the script stops and says which file and which columns it saw.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

from . import config

FSA_RE = re.compile(r"^[ABCEGHJKLMNPRSTVXY]\d[A-Z]$")
MONTHS = {
    "jan": 1, "janv": 1, "janvier": 1, "january": 1,
    "feb": 2, "fev": 2, "fév": 2, "fevr": 2, "févr": 2, "february": 2, "février": 2,
    "mar": 3, "mars": 3, "march": 3,
    "apr": 4, "avr": 4, "april": 4, "avril": 4,
    "may": 5, "mai": 5,
    "jun": 6, "juin": 6, "june": 6,
    "jul": 7, "juil": 7, "july": 7, "juillet": 7,
    "aug": 8, "aout": 8, "août": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9, "septembre": 9,
    "oct": 10, "october": 10, "octobre": 10,
    "nov": 11, "november": 11, "novembre": 11,
    "dec": 12, "déc": 12, "december": 12, "décembre": 12,
}
TYPES = ["consumer_bankruptcies", "consumer_proposals", "business_bankruptcies", "business_proposals"]

LOG: list[str] = []


def log(msg: str) -> None:
    LOG.append(msg)
    print(msg)


def norm(x) -> str:
    return re.sub(r"\s+", " ", str(x)).strip().lower()


def month_from_text(text: str) -> int | None:
    t = norm(text)
    for tok in re.split(r"[^a-zàâçéèêëîïôûùüÿ]+", t):
        if tok in MONTHS:
            return MONTHS[tok]
    return None


def parse_month_value(v) -> int | None:
    """Month from a cell: 3, 3.0, '03', 'March', 'mars', a date or '2022-03'."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if hasattr(v, "month") and not isinstance(v, str):
        return int(v.month)
    t = str(v).strip()
    try:
        f = float(t)
        return int(f) if f.is_integer() and 1 <= f <= 12 else None
    except ValueError:
        pass
    m = re.match(r"^\d{4}[-/](\d{1,2})", t)
    if m:
        return int(m.group(1))
    return month_from_text(t)


def classify_type(text: str) -> str | None:
    """Map a header or a row label to one of the four insolvency types."""
    t = norm(text)
    consumer = "consum" in t
    business = "business" in t or "entreprise" in t or "commerc" in t
    bankrupt = "bankrupt" in t or "faillite" in t
    proposal = "proposal" in t or "proposition" in t
    if "total" in t and not (bankrupt or proposal):
        return None
    if consumer and bankrupt:
        return "consumer_bankruptcies"
    if consumer and proposal:
        return "consumer_proposals"
    if business and bankrupt:
        return "business_bankruptcies"
    if business and proposal:
        return "business_proposals"
    return None


# The real OSB files head the FSA column "Code / Code".
FSA_HEAD = re.compile(r"\bfsa\b|\brta\b|forward sortation|région de tri|^code\b")
TITLE_DATE = re.compile(r"([a-zàâçéèêëîïôûùüÿ]+)\s+(20\d{2})\b")


def find_header(raw: pd.DataFrame) -> tuple[int, int] | None:
    """(row, column) of the FSA header. For each column, find the first row holding
    a real FSA code, then walk up to the nearest cell that names the FSA column.
    This skips title rows such as "Insolvency statistics by FSA" above the table."""
    best = None
    top = raw.iloc[:200]
    for j in range(raw.shape[1]):
        col = top.iloc[:, j].astype(str).str.strip().str.upper()
        hits = col[col.str.match(FSA_RE)]
        if hits.empty:
            continue
        r0 = top.index.get_loc(hits.index[0])
        for i in range(r0 - 1, -1, -1):
            if FSA_HEAD.search(norm(raw.iat[i, j])):
                if best is None or r0 < best[2]:
                    best = (i, j, r0)
                break
    return (best[0], best[1]) if best else None


def header_names(raw: pd.DataFrame, h: int) -> list[str]:
    """Header row, joined with the row above when the header is split over two rows."""
    names = []
    for j in range(raw.shape[1]):
        top = raw.iat[h - 1, j] if h > 0 else None
        cur = raw.iat[h, j]
        parts = [str(p) for p in (top, cur) if pd.notna(p) and str(p).strip()]
        names.append(" / ".join(parts) if parts else f"col{j}")
    return names


def to_count(s: pd.Series) -> pd.Series:
    """Counts as numbers. Suppressed or blank cells become NaN (logged)."""
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def title_month(raw: pd.DataFrame, h: int) -> tuple[int, int] | None:
    """(year, month) from a title row above the header, e.g. "Month: January 2019"."""
    for i in range(h):
        for v in raw.iloc[i]:
            for word, yr in TITLE_DATE.findall(norm(v)):
                if word in MONTHS:
                    return int(yr), MONTHS[word]
    return None


# Per-file tallies for shape D: sheets, filings kept, filings on invalid FSA codes, repeated rows.
TALLY = {"sheets": 0, "kept": 0, "invalid": 0, "codes": set(), "repeats": 0, "no_total": 0}


def parse_titled(raw: pd.DataFrame, h: int, fsa_j: int, type_j: dict[str, int], ym: tuple[int, int],
                 sheet: str, source: str) -> pd.DataFrame:
    """Shape D. Adds up repeated FSA rows and checks the sheet against its Total row."""
    body = raw.iloc[h + 1:]
    code = body.iloc[:, fsa_j].astype(str).str.strip().str.upper()
    nums = pd.DataFrame({t: to_count(body.iloc[:, j]) for t, j in type_j.items()})
    is_total = code.str.startswith("TOTAL")
    has_count = nums.notna().any(axis=1) & ~is_total & ~code.isin(["", "NAN", "NONE"])
    if is_total.any():
        diff = nums[has_count].sum() - nums[is_total].iloc[0].fillna(0)
        if (diff != 0).any():
            sys.exit(f"{source} [{sheet}]: rows do not add up to the Total row: {diff.to_dict()}")
    else:
        TALLY["no_total"] += 1
    valid = has_count & code.str.match(FSA_RE)
    bad = has_count & ~valid
    TALLY["sheets"] += 1
    TALLY["kept"] += int(nums[valid].sum().sum())
    TALLY["invalid"] += int(nums[bad].sum().sum())
    TALLY["codes"] |= set(code[bad])
    TALLY["repeats"] += int(code[valid].duplicated().sum())
    out = nums[valid].assign(fsa=code[valid]).groupby("fsa", as_index=False).sum(min_count=1)
    out["year"], out["month"] = ym
    return out[["fsa", "year", "month", *TYPES]]


def parse_sheet(raw: pd.DataFrame, sheet: str, year: int, source: str) -> pd.DataFrame | None:
    found = find_header(raw)
    if found is None:
        return None
    h, fsa_j = found
    cols = header_names(raw, h)
    type_j = {classify_type(c): j for j, c in enumerate(cols) if classify_type(c)}
    ym = title_month(raw, h)
    if ym and set(type_j) == set(TYPES) and month_from_text(sheet) is None \
            and not any(re.search(r"\bmonth\b|\bmois\b", norm(c)) for c in cols):
        if ym[0] != year:
            sys.exit(f"{source} [{sheet}]: title says {ym[0]}, file is {year}.")
        suffix = re.search(r"\((\d+)\)\s*$", sheet)
        if suffix and int(suffix.group(1)) != ym[1]:
            sys.exit(f"{source} [{sheet}]: title says month {ym[1]}, sheet name says {suffix.group(1)}.")
        return parse_titled(raw, h, fsa_j, type_j, ym, sheet, source)
    df = raw.iloc[h + 1:].copy()
    df.columns = cols
    fsa_col = cols[fsa_j]
    df["fsa"] = df[fsa_col].astype(str).str.strip().str.upper()
    df = df[df["fsa"].str.match(FSA_RE)]
    if df.empty:
        return None

    year_col = next((c for c in cols if re.search(r"\byear\b|année|annee", norm(c))), None)
    month_col = next((c for c in cols if re.search(r"\bmonth\b|\bmois\b|period|période", norm(c))), None)
    type_cols = {classify_type(c): c for c in cols if classify_type(c)}
    month_cols = {c: month_from_text(c) for c in cols if c != month_col and month_from_text(c)}

    # Shape A/B: one column per insolvency type.
    if type_cols:
        out = pd.DataFrame({"fsa": df["fsa"]})
        out["year"] = to_count(df[year_col]) if year_col else year
        if month_col:
            # a date-valued month column also carries the year
            dates = df[month_col].map(lambda v: v.year if hasattr(v, "year") and not isinstance(v, str) else None)
            if not year_col and dates.notna().any():
                out["year"] = dates.fillna(year)
        if month_col:
            out["month"] = df[month_col].map(parse_month_value)
        else:
            m = month_from_text(sheet)
            if m is None:
                log(f"  ! {source} [{sheet}]: no month column and sheet name is not a month, skipped "
                    f"(columns: {cols})")
                return None
            out["month"] = m
        for t in TYPES:
            out[t] = to_count(df[type_cols[t]]) if t in type_cols else pd.NA
        log(f"  {source} [{sheet}]: shape {'A' if month_col else 'B'}, header row {h}, "
            f"fsa='{fsa_col}', month='{month_col or 'sheet name'}', types={ {k: v for k, v in type_cols.items()} }")
        return out

    # Shape C: one row per FSA x type, one column per month.
    if len(month_cols) >= 6:
        label_cols = [c for c in cols if c not in month_cols and c != fsa_col and c != "fsa"]
        df["_type"] = df[label_cols].astype(str).agg(" ".join, axis=1).map(classify_type)
        df = df[df["_type"].notna()]
        long = df.melt(id_vars=["fsa", "_type"], value_vars=list(month_cols), var_name="_m", value_name="n")
        long["month"] = long["_m"].map(month_cols)
        long["n"] = to_count(long["n"])
        out = long.pivot_table(index=["fsa", "month"], columns="_type", values="n", aggfunc="sum").reset_index()
        out["year"] = year
        for t in TYPES:
            if t not in out:
                out[t] = pd.NA
        log(f"  {source} [{sheet}]: shape C (months as columns), header row {h}, {len(month_cols)} month columns")
        return out[["fsa", "year", "month", *TYPES]]

    log(f"  ! {source} [{sheet}]: found FSA column but could not map types or months. Columns: {cols}")
    return None


def read_workbook(path: Path) -> dict[str, pd.DataFrame]:
    engine = "xlrd" if path.suffix == ".xls" else "openpyxl"
    try:
        return pd.read_excel(path, sheet_name=None, header=None, engine=engine, dtype=object)
    except Exception:  # some ".xls" files from the OSB are really xlsx
        return pd.read_excel(path, sheet_name=None, header=None, dtype=object)


def main(raw_dir: Path = config.RAW / "osb", out_path: Path = config.INTERIM / "osb_monthly.parquet") -> pd.DataFrame:
    files = sorted(raw_dir.glob("osb_fsa_monthly_*.xls*"))
    if not files:
        sys.exit(f"No OSB files in {raw_dir}. Run `python -m src.download` first.")
    frames = []
    for path in files:
        year = int(re.search(r"(\d{4})", path.stem).group(1))
        log(f"\n{path.name}")
        TALLY.update(sheets=0, kept=0, invalid=0, codes=set(), repeats=0, no_total=0)
        got = [parse_sheet(raw, name, year, path.name) for name, raw in read_workbook(path).items()]
        got = [g for g in got if g is not None and not g.empty]
        if not got:
            sys.exit(f"Could not parse {path.name}. See data/interim/osb_parse_log.md and adjust parse_osb.py.")
        one = pd.concat(got, ignore_index=True)
        if TALLY["sheets"]:
            # An FSA listed on two provincial sheets is two sets of filings: add them.
            one = one.groupby(["fsa", "year", "month"], as_index=False)[TYPES].sum(min_count=1)
            log(f"  shape D: {TALLY['sheets']} province-month sheets with data, months "
                f"{sorted(int(m) for m in one.month.unique())}; all sheets with a Total row match it "
                f"({TALLY['no_total']} without one)")
            log(f"  filings kept {TALLY['kept']:,}; on invalid FSA codes, dropped {TALLY['invalid']:,} "
                f"(e.g. {', '.join(sorted(TALLY['codes'])[:6])}); repeated FSA rows added up: {TALLY['repeats']}")
        frames.append(one)

    df = pd.concat(frames, ignore_index=True)
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    for t in TYPES:
        df[t] = pd.to_numeric(df[t], errors="coerce")
    # If a file repeats an FSA-month (e.g. a year-to-date sheet), keep one row.
    before = len(df)
    df = df.groupby(["fsa", "year", "month"], as_index=False)[TYPES].max(min_count=1)
    if len(df) < before:
        log(f"\nDropped {before - len(df)} duplicate FSA-month rows.")

    missing = df[["consumer_bankruptcies", "consumer_proposals"]].isna().mean()
    log(f"\nRows: {len(df):,}  FSAs: {df.fsa.nunique():,}  months: {df[['year','month']].drop_duplicates().shape[0]}")
    log(f"Share of missing/suppressed consumer cells: {missing.to_dict()}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    (out_path.parent / "osb_parse_log.md").write_text("# OSB parse log\n\n```\n" + "\n".join(LOG) + "\n```\n")
    return df


if __name__ == "__main__":
    main()
