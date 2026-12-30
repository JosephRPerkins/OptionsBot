import numpy as np
import pandas as pd
import pytest

from optionsbot import backtest as B
from optionsbot.config import SETTINGS

N = 700


def history(tmp_path, n_stocks=40, follow=0.0, seed=1, days=N, trend=0.0015):
    """Random-walk stocks plus SPY. follow > 0 plants a real edge: after each breakout the stock
    keeps drifting the same way for 5 days, so the backtest must find it."""
    from optionsbot.research import indicators
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=days).strftime("%Y-%m-%d")
    conn = B.open_history(str(tmp_path / "h.db"))
    market = rng.normal(0, 0.008, days) + trend * np.sign(np.sin(np.arange(days) / 60))
    names = [f"S{i:02d}" for i in range(n_stocks)]
    for name in names + ["SPY"]:
        r = market + (0 if name == "SPY" else rng.normal(0, 0.012, days))
        if follow and name != "SPY":
            c = 100 * np.exp(np.cumsum(r))
            df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e7})
            side = indicators(df)["breakout_side"]
            for t in np.flatnonzero(side.notna()):
                r[t + 1:t + 6] += follow * (1 if side[t] == "call" else -1)
        c = 100 * np.exp(np.cumsum(r))
        o = np.append(100, c[:-1])
        conn.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?)",
                         [(name, d, *map(float, v)) for d, *v in
                          zip(dates, o, np.maximum(o, c) * 1.004, np.minimum(o, c) * .996, c, rng.uniform(5e6, 1.5e7, days))])
        conn.execute("INSERT INTO fetched VALUES (?,?,?)", (name, days, "2026-01-01"))
    conn.commit()
    return conn, names


def test_option_model_matches_textbook_values():
    assert B.option_value(100, 100, 1, 0.2, True) == pytest.approx(7.9656, abs=1e-3)
    c, p = (B.option_value(110, 100, 0.5, 0.3, x) for x in (True, False))
    assert c - p == pytest.approx(10)                       # put-call parity at zero rates
    assert B.option_value(120.0, 100, 0, 0.3, True) == pytest.approx(20)


def test_regimes_label_trends_and_only_use_the_past():
    up = pd.Series(100 * np.exp(np.linspace(0, 0.5, 200)))
    r = B.regimes(up)
    assert r["regime"].iloc[0] == "early up" and r["regime"].iloc[-1] == "established up"
    assert B.regimes(1 / up)["regime"].iloc[-1] == "established down"
    x = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 300))))
    y = x.copy()
    y.iloc[200:] *= 3                                       # changing the future must not change the past
    pd.testing.assert_frame_equal(B.regimes(x).loc[:199], B.regimes(y).loc[:199])


def test_policy_caps():
    c = B.POLICIES[2]
    assert c.cap("call", "established up", .1) == 0.9 and c.cap("put", "established up", .1) == 0.25
    assert c.cap("put", "early down", .1) == 0.65 and c.cap("call", "flux", .1) == 0.5
    assert B.POLICIES[4].cap("put", "established down", .4) == 0.45
    assert B.POLICIES[0].cap("put", "flux", .9) == 1.0


def events(conn, names):
    cal = B.load_bars(conn, ["SPY"]).set_index("date").index
    return cal, *B.collect_events(conn, names, cal)


def test_events_match_live_signal_and_enter_at_next_open(tmp_path):
    from optionsbot.signals import analyse_stock_detailed
    conn, names = history(tmp_path)
    cal, ev, paths, _ = events(conn, names)
    assert len(ev) > 50
    for i in (0, len(ev) // 2, int((ev["day"] < N - 12).sum()) - 1):
        e = ev.iloc[i]
        df = B.load_bars(conn, [e["symbol"]]).set_index("date")
        sig, _ = analyse_stock_detailed(df.iloc[:e["day"] + 1], SETTINGS)
        assert sig.side == ("call" if e["call"] else "put") and sig.realised_vol == pytest.approx(e["rvol"], rel=1e-4)
        assert e["entry"] == pytest.approx(df["open"].iloc[e["day"] + 1])
        assert paths[i, 0] == pytest.approx(df["close"].iloc[e["day"] + 1] / e["entry"])
        assert e["ret_10"] == pytest.approx(df["close"].iloc[e["day"] + 10] / e["entry"] - 1, abs=1e-5)


def test_finds_a_planted_edge_and_not_one_that_is_absent(tmp_path):
    def verdicts(follow, sub):
        (tmp_path / sub).mkdir()
        conn, names = history(tmp_path / sub, follow=follow, trend=0)
        _, ev, _, _ = events(conn, names)
        ev["dir_5"] = np.where(ev["call"], 1, -1) * ev["ret_5"]
        return B.block_ci(ev["day"].to_numpy(), ev["dir_5"].to_numpy(float))
    _, _, m, lo, _ = verdicts(0.01, "edge")
    assert lo > 0 and m > 0.02
    _, _, m, lo, hi = verdicts(0.0, "none")
    assert lo < 0 < hi


def one_event_book(n=6, call=False):
    ev = pd.DataFrame({"day": [0] * n, "symbol": [f"X{i}" for i in range(n)], "call": call, "entry": 100.0,
                       "breakout_atr": 1.0, "rel_volume": 1.0, "rvol": 0.3})
    reg = pd.DataFrame({"regime": "flux", "market_vol": 0.15}, index=range(60))
    return ev, reg


def test_replay_obeys_limits_and_adds_up():
    ev, reg = one_event_book()
    paths = np.full((6, B.PATH_DAYS), 1.0, np.float32)
    cost, marks, ex, ret = B.model_options(ev, paths)
    run = lambda p: B.replay(ev, cost, marks, ex, reg, 60, p, np.arange(6))
    a, d = run(B.POLICIES[0]), run(B.POLICIES[3])
    assert len(a["trades"]) == 4                                               # max new trades per day
    assert (a["trades"]["cost"] <= 70_000 * 0.015).all()
    assert d["trades"]["cost"].sum() <= 0.3 * 7000                             # flux cap: 30% of the 10%
    pnl = (a["trades"]["cost"] * a["trades"]["ret"]).sum()
    assert a["curve"][-1] == pytest.approx(70_000 + pnl) and pnl < 0           # flat stock: decay and spread


def test_exits_and_unfinished_trades():
    ev, _ = one_event_book(3, call=True)
    paths = np.ones((3, B.PATH_DAYS), np.float32)
    paths[0, 3:] = 1.15
    paths[1, 2:] = 0.90
    paths[2, 5:] = np.nan
    _, marks, ex, ret = B.model_options(ev, paths)
    assert ex[0] == 3 and ret[0] >= 0.5 and ex[1] == 2 and ret[1] <= -0.5
    assert ex[2] == 4 and np.isnan(ret[2])


def test_full_run(tmp_path, capsys):
    conn, names = history(tmp_path)
    B.run(conn, names, str(tmp_path / "out"), shuffles=3)
    out = capsys.readouterr().out
    for text in ("1. THE MARKET", "SANITY CHECK", "2. THE SIGNAL", "3. MODELLED", "4. DIRECTION CAPS", "C variable", "CAVEATS"):
        assert text in out
    assert (tmp_path / "out" / "caps.csv").exists() and (tmp_path / "out" / "equity_curves.csv").exists()


def test_fetch_resumes(tmp_path, monkeypatch):
    import optionsbot.data as D
    calls = []

    def bars(clients, part, s, days, failed):
        calls.append(list(part))
        if "BAD" in part:
            failed.add("BAD")
        idx = pd.MultiIndex.from_product([part, [pd.Timestamp("2026-01-05 05:00", tz="UTC")]], names=["symbol", "timestamp"])
        return pd.DataFrame({c: 1.0 for c in ("open", "high", "low", "close", "volume")}, index=idx)
    monkeypatch.setattr(D, "get_daily_bars", bars)
    conn = B.open_history(str(tmp_path / "f.db"))
    B.fetch_history(None, conn, ["AAA", "BAD", "CCC"], 5, chunk=2)
    B.fetch_history(None, conn, ["AAA", "BAD", "CCC"], 5, chunk=2)
    assert calls == [["AAA", "BAD"], ["CCC"], ["BAD"]]


def test_rising_market_is_reported_as_rising(tmp_path):
    """Guards against a sign or date slip that would make everything look like it falls."""
    conn = B.open_history(str(tmp_path / "up.db"))
    dates = pd.bdate_range("2022-01-03", periods=500).strftime("%Y-%m-%d")
    c = 50 * 1.002 ** np.arange(500)
    for name in ("UP", "SPY"):
        conn.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?)",
                         [(name, d, float(x / 1.002), float(x), float(x / 1.002), float(x), 1e7) for d, x in zip(dates, c)])
    _, ev, _, (total, count) = events(conn, ["UP"])
    for k, h in enumerate(B.HORIZONS):
        want = 1.002 ** h - 1                               # bought at the open, held h closes
        assert total[1, :, k].sum() / count[1, :, k].sum() == pytest.approx(want, rel=1e-6)
        assert ev["call"].all() and ev[f"ret_{h}"].mean() == pytest.approx(want, rel=1e-4)


def test_no_skill_means_zero_before_costs():
    rng = np.random.default_rng(0)
    n, vol = 40_000, 0.35
    steps = rng.normal(-vol**2 / 2 / 252, vol / 252**0.5, (n, B.PATH_DAYS))
    paths = np.exp(np.cumsum(steps, axis=1)).astype(np.float32)
    ev = pd.DataFrame({"call": rng.random(n) < 0.5, "rvol": vol})
    free = B.model_options(ev, paths, spread=0.0, iv_rv=1.0)[3]
    paid = B.model_options(ev, paths)[3]
    assert abs(np.nanmean(free)) < 0.02 and np.nanmean(paid) < -0.05
    print(np.nanmean(free), np.nanmean(paid))
