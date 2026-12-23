"""Run the whole pipeline: download -> parse -> SQL panel -> analysis -> write-ups.

    python run_all.py              # everything
    python run_all.py --skip-download
"""
import sys

from src import analyze, build_panel, download, make_report, parse_census, parse_osb, parse_population, parse_rates

STEPS = [
    ("Download raw data", download.main),
    ("Parse OSB insolvency files", parse_osb.main),
    ("Parse 2021 census", parse_census.main),
    ("Update population since the census", parse_population.main),
    ("Parse Bank of Canada rate", parse_rates.main),
    ("Build panel (DuckDB SQL)", build_panel.main),
    ("Analysis and figures", analyze.main),
    ("Write the research report", make_report.main),
]

if __name__ == "__main__":
    for name, fn in STEPS:
        if name.startswith("Download") and "--skip-download" in sys.argv:
            continue
        print(f"\n== {name}")
        rc = fn()
        if name.startswith("Download") and rc:
            sys.exit("Stopping: fix the failed downloads above, then re-run.")
