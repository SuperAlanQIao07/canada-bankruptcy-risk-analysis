"""Download every raw file into data/raw/. Re-running skips files that already exist.

StatCan's bulk-download pages sit behind a browser check that blocks scripts, so the
census and the FSA boundaries come from StatCan's public APIs instead (same 2021 data).
"""
import html
import io
import json
import re
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi
import pandas as pd

from . import config

HEADERS = {"User-Agent": "Mozilla/5.0 (research project; python urllib)"}
# python.org builds of Python on macOS ship without root certificates, so use certifi's.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def fetch(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip (exists) {dest.name}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=300, context=SSL_CONTEXT) as r, open(dest, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        print(f"  ok   {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return True
    except Exception as e:  # noqa: BLE001 - report and continue with the rest
        if dest.exists():
            dest.unlink()
        print(f"  FAIL {dest.name}: {e}\n       {url}")
        return False


def get(url: str, accept: str = "*/*") -> bytes:
    req = urllib.request.Request(url, headers={**HEADERS, "Accept": accept})
    with urllib.request.urlopen(req, timeout=300, context=SSL_CONTEXT) as r:
        return r.read()


def fetch_census() -> bool:
    """Census Profile 2021 for FSAs, only the characteristics in config.CENSUS_VARS, saved
    with the same column names as StatCan's bulk CSV so parse_census reads either."""
    folder = config.RAW / "census"
    if any(folder.glob("*")):
        print("  skip (exists) census")
        return True
    try:
        xml = get(config.CENSUS_API + "/dataflow/STC_CP/DF_FSA?references=all").decode("utf-8")
        block = re.search(r'<structure:Codelist [^>]*id="CL_CHARACTERISTIC".*?</structure:Codelist>', xml, re.S)[0]
        names = {int(i): html.unescape(n).strip() for i, n in re.findall(
            r'<structure:Code [^>]*id="(\d+)".*?<common:Name xml:lang="en">([^<]*)', block, re.S)}
        ids = {}
        for cid in sorted(names):                    # first occurrence, as in parse_census
            if names[cid] in config.CENSUS_VARS.values():
                ids.setdefault(names[cid], cid)
        missing = set(config.CENSUS_VARS.values()) - set(ids)
        if missing:
            raise ValueError(f"not in the API code list: {missing}")
        key = f"A5..1.{'+'.join(str(i) for i in sorted(ids.values()))}.1"   # all FSAs, both genders, counts
        raw = pd.read_csv(io.BytesIO(get(f"{config.CENSUS_API}/data/STC_CP,DF_FSA/{key}", "text/csv")), low_memory=False)
        out = pd.DataFrame({
            "ALT_GEO_CODE": raw["ALT_GEO_CODE"], "GEO_LEVEL": "Forward sortation area", "GEO_NAME": raw["ALT_GEO_CODE"],
            "CHARACTERISTIC_ID": raw["CHARACTERISTIC"], "CHARACTERISTIC_NAME": raw["CHARACTERISTIC"].map(names),
            "C1_COUNT_TOTAL": raw["OBS_VALUE"]}).sort_values(["ALT_GEO_CODE", "CHARACTERISTIC_ID"])
        folder.mkdir(parents=True, exist_ok=True)
        out.to_csv(folder / "census_2021_fsa_api.csv", index=False, encoding="latin-1")
        print(f"  ok   census_2021_fsa_api.csv ({out.ALT_GEO_CODE.nunique()} FSAs)")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL census: {e}")
        return False


def fetch_boundaries() -> bool:
    """FSA cartographic boundaries from StatCan's map service, simplified to 50 m, EPSG:3347."""
    folder = config.RAW / "boundaries"
    if any(folder.glob("*")):
        print("  skip (exists) boundaries")
        return True
    try:
        base = config.FSA_BOUNDARY_API + "/query?where=1%3D1&f="
        total = json.loads(get(base + "json&returnCountOnly=true"))["count"]
        features: list = []
        while len(features) < total:
            page = json.loads(get(base + "geojson&outFields=CFSAUID&outSR=3347&maxAllowableOffset=50"
                                  f"&orderByFields=OBJECTID&resultRecordCount=200&resultOffset={len(features)}"))
            if not page.get("features"):
                raise ValueError(f"stopped at {len(features)} of {total}: {str(page)[:200]}")
            features += page["features"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "fsa_2021_statcan_api.geojson").write_text(json.dumps(
            {"type": "FeatureCollection", "crs": page["crs"], "features": features}))
        print(f"  ok   fsa_2021_statcan_api.geojson ({len(features)} FSAs)")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL boundaries: {e}")
        return False


def main() -> int:
    ok = True
    print("OSB monthly insolvencies by FSA")
    for year, url in config.OSB_FILES.items():
        ext = ".xls" if url.lower().endswith(".xls") else ".xlsx"
        ok &= fetch(url, config.RAW / "osb" / f"osb_fsa_monthly_{year}{ext}")
    print("Census Profile 2021, FSA")
    ok &= fetch_census()
    print("FSA boundaries 2021")
    ok &= fetch_boundaries()
    print("Bank of Canada policy rate")
    ok &= fetch(config.BOC_POLICY_RATE_URL, config.RAW / "boc" / "policy_rate_V39079.csv")
    if not ok:
        print("\nSome downloads failed. For OSB, copy the current link from the open.canada.ca "
              "dataset page into src/config.py. For the census or boundaries, download the zip by "
              "hand (CENSUS_URL / FSA_BOUNDARY_URL in src/config.py) into data/raw/census or "
              "data/raw/boundaries.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
