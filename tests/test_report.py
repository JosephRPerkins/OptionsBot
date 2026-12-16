import sqlite3
import subprocess
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from optionsbot import report as R
from optionsbot.logbook import Logbook
from synthetic_logbook import build


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("rep") / "demo.db"), days=40, seed=5)


def test_full_report_runs_and_saves(db, tmp_path, capsys):
    since = (date.today() - timedelta(days=10)).isoformat()
    R.run(db, since, str(tmp_path / "out"))
    text = capsys.readouterr().out
    for section in ("1. HEALTH", "2. ACCOUNT", "3. TRADING", "4. OPTION RESULTS", "5. RANKING",
                    "6. SIGNAL TEST", "7. SMALL ACCOUNTS", "8. MARKET", "CAVEATS"):
        assert section in text
    saved = {p.name for p in (tmp_path / "out").iterdir()}
    assert {"report.txt", "runs_per_day.csv", "signal_by_price_band.csv", "option_results_by_role.csv"} <= saved
    bands = pd.read_csv(tmp_path / "out" / "signal_by_price_band.csv")["price_band"].drop_duplicates().tolist()
    lows = [float(str(b).split("-")[0].rstrip("+")) for b in bands]
    assert lows == sorted(lows)


def test_empty_logbook(tmp_path, capsys):
    path = str(tmp_path / "empty.db")
    Logbook(command="scan", path=path).finish("ok")
    R.run(path)
    out = capsys.readouterr().out
    assert "No shadow signals yet" in out and "No follow-ups yet" in out


def test_missing_logbook_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError):
        R.load(str(tmp_path / "nope.db"), None)


def test_mean_ci_and_excess():
    n, m, lo, hi = R.mean_ci(pd.Series([0.01] * 50 + [0.03] * 50))
    assert n == 100 and m == pytest.approx(0.02) and lo < 0.02 < hi and lo > 0
    assert np.isnan(R.mean_ci(pd.Series([0.1, 0.2]))[2])
    f = pd.DataFrame({"date": ["d"] * 3, "breakout_side": ["call", "put", None],
                      "ret_1": [0.05, -0.04, 0.02], "dir_ret_1": [0.05, 0.04, 0.02]})
    e = R.excess_returns(f, horizons=(1,))
    day = (0.05 - 0.04 + 0.02) / 3
    assert e["excess_1"].tolist() == pytest.approx([0.05 - day, 0.04 + day, 0.02 - day])


def test_cli_needs_no_alpaca_keys(db, tmp_path):
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": "."}
    out = subprocess.run([sys.executable, "-m", "optionsbot", "report", "--db", db, "--days", "7"],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert "OptionsBot report" in out.stdout
