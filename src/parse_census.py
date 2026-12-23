"""Extract the census variables we need from the 2021 Census Profile for FSAs.

The StatCan CSV is long (one row per FSA x characteristic, ~4 million rows), so
it is read in chunks and only the characteristics named in config.CENSUS_VARS are kept.

Output: data/interim/census_fsa.parquet, one row per FSA.

    python -m src.parse_census            # build the table
    python -m src.parse_census --inspect  # check every characteristic name matches
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

from . import config

USECOLS = ["ALT_GEO_CODE", "GEO_LEVEL", "GEO_NAME", "CHARACTERISTIC_ID", "CHARACTERISTIC_NAME", "C1_COUNT_TOTAL"]


def open_csv(path: Path):
    """Return a text handle to the data CSV inside the StatCan zip (or a plain CSV)."""
    if path.suffix == ".zip":
        z = zipfile.ZipFile(path)
        name = next(n for n in z.namelist() if n.lower().endswith(".csv") and "data" in n.lower())
        return io.TextIOWrapper(z.open(name), encoding="latin-1")
    return open(path, encoding="latin-1")


def first_ids(path: Path) -> dict[str, int]:
    """CHARACTERISTIC_ID of the first occurrence of each wanted name (IDs are the same for every FSA)."""
    wanted = set(config.CENSUS_VARS.values())
    found: dict[str, int] = {}
    for chunk in pd.read_csv(open_csv(path), usecols=["CHARACTERISTIC_ID", "CHARACTERISTIC_NAME"], chunksize=200_000):
        chunk["CHARACTERISTIC_NAME"] = chunk["CHARACTERISTIC_NAME"].astype(str).str.strip()
        for cid, name in chunk[["CHARACTERISTIC_ID", "CHARACTERISTIC_NAME"]].drop_duplicates().itertuples(index=False):
            if name in wanted and name not in found:
                found[name] = int(cid)
        # one FSA's full block contains every characteristic; stop once all names are found
        if len(found) == len(wanted):
            break
    return found


def main(path: Path | None = None, out_path: Path = config.INTERIM / "census_fsa.parquet", inspect: bool = False) -> pd.DataFrame:
    path = path or next((config.RAW / "census").glob("*"), None)
    if path is None:
        sys.exit("No census file in data/raw/census. Run `python -m src.download` first.")

    ids = first_ids(path)
    missing = [v for v in config.CENSUS_VARS.values() if v not in ids]
    for col, name in config.CENSUS_VARS.items():
        print(f"  {'ok ' if name in ids else 'MISSING'} {col:28s} id={ids.get(name, '-')!s:6s} {name}")
    if missing:
        sys.exit("Fix these names in config.CENSUS_VARS (copy the exact CHARACTERISTIC_NAME from the CSV).")
    if inspect:
        return pd.DataFrame()

    keep_ids = {ids[name]: col for col, name in config.CENSUS_VARS.items()}
    parts = []
    for chunk in pd.read_csv(open_csv(path), usecols=USECOLS, chunksize=500_000, low_memory=False):
        chunk = chunk[chunk["CHARACTERISTIC_ID"].isin(keep_ids)]
        parts.append(chunk)
    long = pd.concat(parts)
    long = long[long["GEO_LEVEL"].astype(str).str.contains("Forward sortation", case=False)
                | long["ALT_GEO_CODE"].astype(str).str.match(r"^[A-Z]\d[A-Z]$")]
    long["var"] = long["CHARACTERISTIC_ID"].map(keep_ids)
    long["value"] = pd.to_numeric(long["C1_COUNT_TOTAL"], errors="coerce")
    wide = long.pivot_table(index="ALT_GEO_CODE", columns="var", values="value", aggfunc="first").reset_index()
    wide = wide.rename(columns={"ALT_GEO_CODE": "fsa"})

    # Derived variables
    wide["pop_15plus"] = wide["pop_total"] - wide["pop_0_14"]
    wide["renter_pct"] = 100 * wide["hh_renter"] / wide["hh_tenure_total"]
    wide["immigrant_pct"] = 100 * wide["immigrants"] / wide["immig_total"]
    wide["new_homes_pct"] = 100 * wide["homes_new"] / wide["homes_total"]   # built 2016-2021
    wide["province"] = wide["fsa"].str[0].map(config.FSA_PROVINCE)

    print(f"  census rows: {len(wide):,} FSAs")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(out_path, index=False)
    return wide


if __name__ == "__main__":
    main(inspect="--inspect" in sys.argv)
