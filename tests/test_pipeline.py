"""End-to-end test on SYNTHETIC data (see tests/make_fixtures.py). Run: pytest -q"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    env = {**os.environ, "PROJECT_WORK_DIR": str(work), "PYTHONPATH": str(REPO), "SKIP_PDF": "1"}
    code = ("import sys, pickle; sys.path.insert(0, %r); from tests.make_fixtures import make; "
            "r = make(__import__('pathlib').Path(%r)); r['truth'].to_parquet(%r)") % (str(REPO), str(work), str(work / "truth.parquet"))
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=REPO)
    subprocess.run([sys.executable, "run_all.py", "--skip-download"], check=True, env=env, cwd=REPO)
    return work


def test_osb_parser_handles_all_four_layouts(work):
    osb = pd.read_parquet(work / "data/interim/osb_monthly.parquet")
    truth = pd.read_parquet(work / "truth.parquet")
    got = osb.groupby("year")[["consumer_bankruptcies", "consumer_proposals"]].sum()
    exp = truth.groupby("year")[["consumer_bankruptcies", "consumer_proposals"]].sum()
    pd.testing.assert_frame_equal(got.astype(int), exp.astype(int), check_names=False)
    assert osb[["year", "month"]].drop_duplicates().shape[0] == 94   # Jan 2019 .. Oct 2026


def test_census_uses_first_occurrence_and_derives(work):
    c = pd.read_parquet(work / "data/interim/census_fsa.parquet")
    assert (c.pop_0_14 > 0).all() and (c.hh_renter > 0).all()       # not the -999 duplicates
    assert c.renter_pct.between(0, 100).all()


def test_panel_is_complete_and_filtered(work):
    m = pd.read_parquet(work / "data/processed/fsa_month.parquet")
    ch = pd.read_parquet(work / "data/processed/fsa_change.parquet")
    assert (m.pop_15plus >= 2000).all()
    assert m.groupby("fsa").size().nunique() == 1                     # balanced FSA x month grid
    assert ((ch.months_base == 12) & (ch.months_latest == 12)).all()


def test_population_grows_from_the_census_count(work):
    p = pd.read_parquet(work / "data/interim/population_fsa.parquet")
    c = pd.read_parquet(work / "data/interim/census_fsa.parquet").set_index("fsa").pop_15plus
    p["ratio"] = p.pop_15plus / p.fsa.map(c)
    at = p.groupby("month_start").ratio
    assert (at.max() - at.min()).max() < 0.005                        # planted: 1.5% a year everywhere
    assert abs(p[p.month_start == "2025-07-01"].ratio.mean() - 1.015 ** 4) < 0.003
    m = pd.read_parquet(work / "data/processed/fsa_month.parquet")
    assert (m.groupby("fsa").pop_15plus.last() > m.groupby("fsa").pop_15plus.first()).all()


def test_did_recovers_planted_effect(work):
    r = json.loads((work / "reports/results.json").read_text())
    # planted: +1.5 per 1,000 per 10 points of mortgage share; top vs bottom quintile differ by ~30 points
    assert 2.5 < r["did"]["estimate"] < 6.5 and r["did"]["p"] < 0.01
    checks = r["did"]["checks"]
    assert len(checks) == 4 and abs(checks[0]["estimate"] - r["did"]["estimate"]) < 0.01   # same estimator, collapsed
    assert all(2.0 < c["estimate"] < 7.0 for c in checks)
    assert r["early_warning"]["cv_auc"]["gradient_boosting"] > 0.7


def test_outputs_written(work):
    for f in ["data/processed/report.html", "reports/resume_bullets.md", "figures/01_national_trend.png",
              "figures/02_provinces.png", "figures/04_mortgage_gap.png", "figures/07_map_toronto.png"]:
        assert (work / f).exists(), f
