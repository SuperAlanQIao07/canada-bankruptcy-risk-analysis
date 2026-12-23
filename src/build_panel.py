"""Run sql/build_panel.sql in DuckDB and export the analysis tables to data/processed/."""
from pathlib import Path

import duckdb

from . import config


def main(db_path: Path = config.PROCESSED / "insolvency.duckdb") -> None:
    sql = (config.ROOT / "sql" / "build_panel.sql").read_text().format(
        osb=config.INTERIM / "osb_monthly.parquet",
        census=config.INTERIM / "census_fsa.parquet",
        pop=config.INTERIM / "population_fsa.parquet",
        pop_province=config.INTERIM / "population_province.parquet",
        letters=", ".join(f"('{a}', '{b}')" for a, b in config.FSA_PROVINCE.items()),
        rates=config.INTERIM / "policy_rate_monthly.csv",
        min_pop=config.MIN_ADULT_POP,
        baseline=config.BASELINE_YEAR,
    )
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute(sql)
    for t in ["fsa_month", "fsa_change", "national_month", "windows", "province_month"]:
        con.execute(f"COPY {t} TO '{config.PROCESSED / (t + '.parquet')}' (FORMAT parquet)")
        n = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        print(f"  {t:15s} {n:>8,} rows")
    w = con.execute("SELECT * FROM windows").fetchdf().iloc[0]
    print(f"  baseline {w.base_start:%Y-%m}..{w.base_end:%Y-%m}, latest {w.latest_start:%Y-%m}..{w.latest_end:%Y-%m}")
    con.close()


if __name__ == "__main__":
    main()
