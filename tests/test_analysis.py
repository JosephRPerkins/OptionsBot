from datetime import date, timedelta
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from optionsbot.analysis import (
    add_pick_group, baseline_forward, followup_at_horizons, summarise_followup, contract_passes, decision_forward, forward_returns, funnel,
    load_logbook, option_side, reasons_table, reject_categories, signal_history,
    summarise_forward, threshold_sweep, trade_outcomes,
)
from optionsbot.config import SETTINGS
from optionsbot.contracts import evaluate_contracts
from optionsbot.signals import analyse_stock_detailed
from synthetic_logbook import build


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    path = build(str(tmp_path_factory.mktemp("lb") / "demo.db"), days=40, seed=3)
    return load_logbook(path)


def _bars(symbol, closes, start="2024-01-01", volume=5_000_000):
    idx = pd.bdate_range(start=start, periods=len(closes))
    return pd.DataFrame({"symbol": symbol, "date": idx, "close": closes, "volume": volume})


# ---- reasons ------------------------------------------------------------------------
def test_reject_categories_strip_numbers_and_split():
    assert reject_categories("wide spread (12.0%); low open interest (40)") == [
        "wide spread", "low open interest"]
    assert reject_categories("IV/RV too high (1.45)") == ["IV/RV too high"]
    assert reject_categories("one contract costs 400.00, budget left is 300.00") == [
        "one contract costs #, budget left is #"]
    assert reject_categories("already exposed to AAPL") == ["already exposed to <symbol>"]
    assert reject_categories("avg dollar volume 1,234 below minimum 50,000,000") == [
        "avg dollar volume # below minimum #"]
    assert reject_categories(None) == [] and reject_categories(float("nan")) == []


def test_reasons_table_counts_each_category():
    df = pd.DataFrame({"reject_reason": ["wide spread (5%)", "wide spread (9%); low open interest (3)", None]})
    r = reasons_table(df)
    assert r["wide spread"] == 2 and r["low open interest"] == 1
    assert reasons_table(pd.DataFrame()).empty


def test_option_side():
    assert option_side("AAPL250117C00150000") == "call"
    assert option_side("AAPL250117P00150000") == "put"
    assert option_side("AAPL") is None


# ---- signal replay must match the live screener -------------------------------------
def test_signal_history_matches_live_signal_everywhere():
    rng = np.random.default_rng(11)
    n = 420
    drift = np.repeat(rng.normal(0.001, 0.006, n // 50 + 1), 50)[:n]
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.012)))
    bars = _bars("XYZ", close)
    hist = signal_history(bars, SETTINGS)
    assert len(hist) > 5, "test series should produce some signals"
    by_date = dict(zip(hist["date"], hist["side"]))

    for i in range(SETTINGS.min_bars - 5, n + 1):
        df = bars.iloc[:i]
        live, _ = analyse_stock_detailed(df.set_index("date"), SETTINGS)
        replayed = by_date.get(df["date"].iloc[-1])
        assert (live.side if live else None) == replayed, f"mismatch at bar {i}"


def test_signal_cooldown_spaces_events_out():
    rng = np.random.default_rng(5)
    close = 100 * np.exp(np.cumsum(rng.normal(0.003, 0.01, 420)))
    bars = _bars("XYZ", close)
    all_events = signal_history(bars, SETTINGS)
    spaced = signal_history(bars, SETTINGS, cooldown=20)
    assert 0 < len(spaced) < len(all_events)
    pos = [bars["date"].searchsorted(d) for d in spaced["date"]]
    assert all(b - a > 20 for a, b in zip(pos, pos[1:]))


# ---- forward returns ----------------------------------------------------------------
def test_forward_returns_direction_and_edges():
    bars = _bars("AAA", [100, 110, 121, 133.1, 146.41, 161.05])
    d = bars["date"]
    events = pd.DataFrame([
        {"symbol": "AAA", "date": d[1], "side": "call"},
        {"symbol": "AAA", "date": d[1], "side": "put"},
        {"symbol": "AAA", "date": d[1] + pd.Timedelta(hours=5), "side": "call"},  # between bars
        {"symbol": "AAA", "date": d[5], "side": "call"},                           # no future bars
        {"symbol": "ZZZ", "date": d[1], "side": "call"},                           # unknown symbol
    ])
    f = forward_returns(bars, events, horizons=(1, 2))
    assert f["fwd_1d"].iloc[0] == pytest.approx(0.10) and f["dir_1d"].iloc[0] == pytest.approx(0.10)
    assert f["dir_1d"].iloc[1] == pytest.approx(-0.10)            # put flips the sign
    assert f["fwd_2d"].iloc[0] == pytest.approx(0.21)
    assert f["fwd_1d"].iloc[2] == pytest.approx(0.10)             # priced at last bar on/before
    assert np.isnan(f["fwd_1d"].iloc[3]) and np.isnan(f["fwd_1d"].iloc[4])


def test_forward_returns_empty_events():
    f = forward_returns(_bars("AAA", [1, 2, 3]), pd.DataFrame(columns=["symbol", "date", "side"]))
    assert f.empty and "dir_5d" in f.columns


def test_summarise_and_baseline():
    bars = _bars("AAA", [100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120])
    base = baseline_forward(bars, horizons=(5,))
    call = base[base["side"] == "call"].iloc[0]
    put = base[base["side"] == "put"].iloc[0]
    assert call["hit_rate"] == 1.0 and call["mean"] > 0 and put["hit_rate"] == 0.0 and put["mean"] < 0

    ev = pd.DataFrame({"symbol": ["AAA"] * 2, "date": [bars["date"][0], bars["date"][1]], "side": ["call", "put"]})
    s = summarise_forward(forward_returns(bars, ev, (5,)), (5,))
    assert set(s["side"]) == {"call", "put"} and (s["n"] == 1).all()


# ---- contract filter replay ---------------------------------------------------------
def test_contract_passes_matches_live_filter_and_sweep_is_monotone():
    day = date(2024, 6, 3)
    rng = np.random.default_rng(2)
    contracts, snaps = [], {}
    for k in range(40):
        sym = f"AAA{(day + timedelta(days=40)):%y%m%d}C{100000 + k * 1000:08d}"
        mid = rng.uniform(0.5, 5)
        half = mid * rng.uniform(0.001, 0.3)
        contracts.append(NS(symbol=sym, strike_price="100", expiration_date=day + timedelta(days=40),
                            open_interest=str(int(rng.integers(0, 800))), close_price="1"))
        snaps[sym] = NS(latest_quote=NS(bid_price=mid - half, ask_price=mid + half, bid_size=1, ask_size=1),
                        latest_trade=None, implied_volatility=float(rng.uniform(0.2, 0.7)),
                        greeks=None) if k % 9 else None   # a few with no snapshot
    rows = evaluate_contracts(contracts, snaps, "AAA", "call", 100.0, 0.30, SETTINGS, day)
    c = pd.DataFrame(rows)
    ok = contract_passes(c, SETTINGS.max_spread_pct, SETTINGS.min_open_interest, SETTINGS.max_iv_rv_ratio)
    assert (ok == (c["status"] != "rejected")).all()

    base = dict(max_spread_pct=0.10, min_open_interest=100, max_iv_rv_ratio=1.3)
    sweep = threshold_sweep(c.assign(run_id="r1"), "max_spread_pct", [0.02, 0.05, 0.10, 0.30], base)
    assert sweep["contracts_passing"].is_monotonic_increasing
    assert threshold_sweep(pd.DataFrame(), "max_spread_pct", [0.1], base).empty


# ---- against a full synthetic logbook -----------------------------------------------
def test_load_logbook_shapes(tables):
    assert all(len(tables[n]) > 0 for n in ["runs", "underlying_scans", "contract_candidates",
                                            "decisions", "position_snapshots", "underlying_bars"])
    assert "run_date" in tables["decisions"].columns and tables["decisions"]["run_date"].notna().all()
    assert str(tables["decisions"]["ts"].dtype).startswith("datetime64")
    assert set(tables["runs"]["status"]) == {"ok", "error"}


def test_load_logbook_missing_file_is_helpful(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run the bot first"):
        load_logbook(str(tmp_path / "nope.db"))


def test_funnel_never_widens(tables):
    f = funnel(tables)
    assert len(f) > 0 and (f["command"] == "trade").all()
    assert (f["scanned"] >= f["liquid"]).all() and (f["liquid"] >= f["signal"]).all()
    assert (f["signal"] >= f["contract_selected"]).all()
    assert (f["contract_selected"] >= f["buy_approved"]).all() and (f["buy_approved"] >= f["orders_sent"]).all()
    assert f["orders_sent"].sum() == ((tables["decisions"]["action"] == "BUY") &
                                      (tables["decisions"]["submitted"] == 1)).sum()


def test_trade_outcomes_cover_every_sent_buy(tables):
    d, p = tables["decisions"], tables["position_snapshots"]
    out = trade_outcomes(d, p)
    sent = d[(d["action"] == "BUY") & (d["submitted"] == 1)]
    assert len(out) == len(sent) > 0
    closed = out[out["status"].str.startswith("closed")]
    assert len(closed) > 0
    expected = (closed["exit_price"] - closed["entry"]) * closed["qty"] * 100
    assert np.allclose(closed["pnl_usd"], expected)
    assert set(out["status"]) <= {"open", "no position seen"} | set(closed["status"])


def test_decision_forward_has_buy_and_ignore(tables):
    f = decision_forward(tables["decisions"], tables["underlying_bars"], horizons=(5,))
    assert {"BUY", "IGNORE"} <= set(f["action"])
    assert "dir_5d" in f.columns and f["dir_5d"].notna().any()
    s = summarise_forward(f, (5,), by="action")
    assert set(s["action"]) == {"BUY", "IGNORE"}


# ---- end-of-day follow-ups ----------------------------------------------------------
def test_followup_rows_are_well_formed(tables):
    f = tables["contract_followups"]
    assert len(f) > 100 and set(f["status"]) <= {"tracked", "expired", "no_quote"}
    assert set(f["role"]) <= {"bought", "would_buy", "ignored", "selected", "passed", "sampled"}
    assert not f.duplicated(["contract", "followup_date"]).any()           # one row per contract per day
    expired = f[f["status"] == "expired"]
    assert len(expired) > 0 and not expired.duplicated("contract").any()   # settled exactly once
    for r in expired.itertuples():                                         # nothing after settlement
        later = f[(f["contract"] == r.contract) & (f["followup_date"] > r.followup_date)]
        assert later.empty
    calls = expired[expired["side"] == "call"]
    assert np.allclose(calls["settle_value"], (calls["spot"] - calls["strike"]).clip(lower=0), atol=1e-3)
    puts = expired[expired["side"] == "put"]
    assert np.allclose(puts["settle_value"], (puts["strike"] - puts["spot"]).clip(lower=0), atol=1e-3)


def test_followup_at_horizons_picks_one_observation_per_contract(tables):
    f = tables["contract_followups"]
    at = followup_at_horizons(f, horizons=(1, 7, 14), tolerance=3)
    assert set(at["horizon_days"]) == {1, 7, 14}
    assert not at.duplicated(["contract", "horizon_days"]).any()
    assert ((at["days_since_seen"] >= at["horizon_days"]) & (at["days_since_seen"] <= at["horizon_days"] + 3)).all()
    assert at["status"].isin(["tracked", "expired"]).all()


def test_summarise_followup_counts_and_groups(tables):
    f = add_pick_group(tables["contract_followups"])
    assert set(f["group"]) == {"picked", "passed (alternatives)"}
    at = followup_at_horizons(f, horizons=(7,))
    for by in ("role", "group"):
        s = summarise_followup(at, by=by)
        assert s["n"].sum() == len(at) and s["hit_rate"].between(0, 1).all()
    mean_all = at["mid_return"].mean()
    s = summarise_followup(at, by="group")
    assert (s["mean_mid_return"] * s["n"]).sum() / s["n"].sum() == pytest.approx(mean_all)


def test_followup_helpers_cope_with_no_data():
    empty = pd.DataFrame()
    assert followup_at_horizons(empty).empty and summarise_followup(empty).empty


def test_old_logbook_without_followup_table_still_loads_and_exports(tmp_path):
    from optionsbot.logbook import export_csv
    from optionsbot.logbook import Logbook as LB
    log = LB(command="scan", path=str(tmp_path / "old.db"))
    log.finish("ok"); log.conn.execute("DROP TABLE contract_followups"); log.conn.commit(); log.conn.close()
    t = load_logbook(str(tmp_path / "old.db"))
    assert t["contract_followups"].empty and "role" in t["contract_followups"].columns
    out = export_csv(out_dir=str(tmp_path / "x"), path=str(tmp_path / "old.db"))
    assert (out / "contract_followups.csv").exists()


# ---- research analysis ---------------------------------------------------------------
def test_shadow_forward_and_summary(tables):
    from optionsbot.analysis import band_order, shadow_forward, summarise_shadow
    sh, bars = tables["shadow_signals"], tables["underlying_bars"]
    assert len(sh) > 500 and sh["price_band"].nunique() >= 5
    fwd = shadow_forward(sh, bars)
    sym = fwd.dropna(subset=["ret_5"]).iloc[0]
    b = bars[bars["symbol"] == sym["symbol"]].sort_values("date").reset_index(drop=True)
    k = b.index[b["date"] == sym["date"]][0]
    assert sym["ret_5"] == pytest.approx(b["close"][k + 5] / b["close"][k] - 1)
    puts = fwd[(fwd["breakout_side"] == "put") & fwd["ret_5"].notna()]
    assert (puts["dir_ret_5"] == -puts["ret_5"]).all()
    summ = summarise_shadow(fwd[fwd["breakout_side"].notna()])
    assert set(summ["horizon"]) <= {1, 5, 10, 20} and (summ["n"] > 0).all()
    assert band_order(["100+", "5-10", "0-5", "25-50"]) == ["0-5", "5-10", "25-50", "100+"]


def test_affordability_and_closed_trades(tables):
    from optionsbot.analysis import closed_trade_summary, sample_affordability
    aff = sample_affordability(tables["contract_candidates"])
    assert len(aff) >= 4 and (aff["median_cost"] > 0).all()
    assert list(aff["price_band"].astype(str)) == sorted(aff["price_band"].astype(str), key=lambda b: float(b.split("-")[0].rstrip("+")))
    summ = closed_trade_summary(tables["closed_trades"])
    assert summ["closed trades"] > 0 and "win rate" in summ


def test_rank_outcomes(tables):
    from optionsbot.analysis import rank_outcomes
    d = tables["decisions"]
    assert d.loc[d["action"].isin(["BUY", "IGNORE"]), "score"].notna().any()
    out = rank_outcomes(tables["contract_followups"], d)
    assert not out.empty and set(out["score_group"].astype(str)) <= {"low score", "middle score", "high score"}
