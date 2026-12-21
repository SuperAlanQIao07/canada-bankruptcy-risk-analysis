"""Turn the Bank of Canada Valet CSV into a clean monthly policy-rate table.

Output: data/interim/policy_rate_monthly.csv (date = first of month, policy_rate = month-end level)
"""
import io
from pathlib import Path

import pandas as pd

from . import config


def main(path: Path = config.RAW / "boc" / "policy_rate_V39079.csv",
         out_path: Path = config.INTERIM / "policy_rate_monthly.csv") -> pd.DataFrame:
    text = path.read_text(encoding="utf-8-sig")
    # The Valet CSV starts with metadata blocks; observations follow the "OBSERVATIONS" line.
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().strip('"').lower() == "date" or l.lower().startswith('"date"') or l.lower().startswith("date,"))
    obs = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    obs.columns = ["date", "policy_rate"] + list(obs.columns[2:])
    obs["date"] = pd.to_datetime(obs["date"], errors="coerce")
    obs["policy_rate"] = pd.to_numeric(obs["policy_rate"], errors="coerce")
    obs = obs.dropna(subset=["date", "policy_rate"]).set_index("date")
    monthly = obs["policy_rate"].resample("MS").last().ffill().reset_index()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(out_path, index=False)
    print(f"  policy rate: {monthly.date.min():%Y-%m} to {monthly.date.max():%Y-%m}")
    return monthly


if __name__ == "__main__":
    main()
