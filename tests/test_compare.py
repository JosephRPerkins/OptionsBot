import numpy as np
import pandas as pd
import pytest

from optionsbot import backtest as B
from optionsbot import compare as C


def history(tmp_path, drift, n=60, days=1100, seed=3):
    """drift(rng, n) -> each stock's own steady daily drift (persistent drift = momentum works)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=days).strftime("%Y-%m-%d")
    conn = B.open_history(str(tmp_path / "h.db"))
    d = np.append(drift(rng, n), 0.0)
    names = [f"S{i:02d}" for i in range(n)]
    for k, name in enumerate(names + ["SPY"]):
        c = 100 * np.exp(np.cumsum(rng.normal(d[k], 0.015, days)))
        o = np.append(100, c[:-1])
        conn.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?)",
                         [(name, x, *map(float, v)) for x, *v in
                          zip(dates, o, np.maximum(o, c) * 1.004, np.minimum(o, c) * .996, c, rng.uniform(5e7, 2e8, days))])
        conn.execute("INSERT INTO fetched VALUES (?,?,?)", (name, days, "x"))
    conn.commit()
    return conn, names


def trades(conn, names):
    cal = B.load_bars(conn, ["SPY"]).set_index("date").index
    return cal, C.collect(conn, names, cal, C.SETTINGS, 0.05)


def test_option_price_with_interest():
    c, p = (C.option_price(100, 100, 1, 0.2, x, 0.05) for x in (True, False))
    assert c == pytest.approx(10.4506, abs=1e-3) and p == pytest.approx(5.5735, abs=1e-3)


def test_long_hold_exits():
    paths = np.ones((3, C.HOLD))
    paths[2, 10:] = np.nan
    trend = np.array([5, 10**6, 10**6])
    _, ret, held = C.option_trades(paths, np.full(3, True), np.full(3, 0.3), C.LONG, trend, 0.05)
    assert held[0] == 6 and held[1] == C.HOLD and np.isnan(ret[2])
    assert ret[1] < ret[0] < 0                            # a flat stock loses more the longer it is held


def test_spaced():
    assert C.spaced(np.array([1, 2, 3, 21, 22, 60])).tolist() == [1, 21, 60]


def test_finds_real_momentum_but_not_in_noise(tmp_path):
    for sub, drift, works in (("a", lambda r, n: r.normal(0, 0.002, n), True), ("b", lambda r, n: np.zeros(n), False)):
        (tmp_path / sub).mkdir()
        cal, t = trades(*history(tmp_path / sub, drift))
        s = C.summarise(t).set_index("rule")
        m = s.loc["4 momentum, long hold"]
        assert (m["edge_low"] > 0) == works, s
        assert s.loc["0 no signal, long hold", "verdict"] == "baseline"


def test_signals_only_use_the_past(tmp_path):
    conn, names = history(tmp_path, lambda r, n: r.normal(0, 0.001, n), n=3)
    df = B.load_bars(conn, names[:1]).set_index("date")
    day = np.arange(len(df))
    cut = 700
    full = pd.concat(C.stock_trades("x", df, day, C.SETTINGS, 0.05)[0])
    part = pd.concat(C.stock_trades("x", df.iloc[:cut], day[:cut], C.SETTINGS, 0.05)[0])
    key = ["rule", "day", "sign", "contract"]
    a = full[full["day"] < cut - 1].sort_values(key)[key].reset_index(drop=True)
    b = part.sort_values(key)[key].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_report_runs_and_protects_held_back_period(tmp_path, capsys, monkeypatch):
    conn, names = history(tmp_path, lambda r, n: np.zeros(n), n=40)
    real = C.summarise
    monkeypatch.setattr(C, "summarise", lambda t: real(t).assign(verdict=lambda d: d["verdict"].where(d["verdict"] == "baseline", "fail")))
    C.run(conn, names, str(tmp_path / "o"))
    out = capsys.readouterr().out
    assert "Nothing got through" in out and "3. YEAR BY YEAR" in out
    monkeypatch.setattr(C, "summarise", lambda t: real(t).assign(verdict=lambda d: d["verdict"].where(d["verdict"] == "baseline", "PASS")))
    C.run(conn, names, str(tmp_path / "o"))
    assert "Held up in both periods: 1 today's bot" in capsys.readouterr().out
