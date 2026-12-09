import json
import sqlite3

import pandas as pd
import pytest

from optionsbot.config import RISK
from optionsbot.orders import plan_trades
from optionsbot.ranking import breakout_atr, rank_candidates, score_detail
from optionsbot.risk import Exposure
from optionsbot.screener import log_plans
from optionsbot.logbook import Logbook


def cand(sym, b_atr, rv, spread, ivrv, side="call"):
    return {"symbol": sym, "side": side, "contract": f"{sym}270115C00100000", "bid": 0.95, "ask": 1.05,
            "breakout_atr": b_atr, "rel_volume": rv, "spread_pct": spread, "iv_rv": ivrv}


def test_breakout_atr():
    assert breakout_atr("call", 105, 100, 90, 0.02) == pytest.approx(5 / 2.1)
    assert breakout_atr("put", 85, 100, 90, 0.02) == pytest.approx(5 / 1.7)
    assert breakout_atr("call", 105, 100, 90, None) is None
    assert breakout_atr("call", 105, 100, 90, 0) is None


def test_best_on_everything_ranks_first_and_alphabet_no_longer_decides():
    c = pd.DataFrame([cand("AAA", 0.1, 1.0, 0.09, 1.2), cand("ZZZ", 2.0, 4.0, 0.01, 0.6),
                      cand("MMM", 1.0, 2.0, 0.05, 0.9)])
    r = rank_candidates(c)
    assert list(r["symbol"]) == ["ZZZ", "MMM", "AAA"] and list(r["rank"]) == [1, 2, 3]
    assert r["score"].iloc[0] == pytest.approx(1.0) and r["score"].is_monotonic_decreasing
    assert set(r.filter(like="score_").columns) == {"score_breakout", "score_rel_volume", "score_spread", "score_iv_rv"}


def test_missing_values_are_neutral_and_single_candidate_is_half():
    c = pd.DataFrame([cand("AAA", None, 2.0, 0.05, 1.0), cand("BBB", 1.0, 2.0, 0.05, 1.0), cand("CCC", 0.5, 2.0, 0.05, 1.0)])
    r = rank_candidates(c).set_index("symbol")
    assert r.loc["AAA", "score_breakout"] == 0.5
    assert rank_candidates(pd.DataFrame([cand("ONE", 1, 1, 0.05, 1)]))["score"].iloc[0] == 0.5
    assert rank_candidates(pd.DataFrame()).empty


def test_weights_change_order():
    import dataclasses
    from optionsbot.config import RANK
    c = pd.DataFrame([cand("VOL", 0.1, 9.0, 0.05, 1.0), cand("BRK", 3.0, 1.0, 0.05, 1.0)])
    assert rank_candidates(c)["symbol"].iloc[0] == "BRK"
    only_volume = dataclasses.replace(RANK, w_breakout=0, w_rel_volume=1, w_spread=0, w_iv_rv=0)
    assert rank_candidates(c, only_volume)["symbol"].iloc[0] == "VOL"


def test_four_trades_per_run_taken_in_rank_order(tmp_path):
    assert RISK.max_new_trades_per_run == 4
    c = pd.DataFrame([cand(s, i, i, 0.05, 1.0) for i, s in enumerate("ABCDEF")])
    plans = plan_trades(rank_candidates(c), Exposure(0, 0.0, frozenset(), 71_000))
    bought = [p["symbol"] for p in plans if p["decision"].approved]
    assert bought == ["F", "E", "D", "C"]
    assert all("max new trades" in p["decision"].reason for p in plans if p["symbol"] in "AB")

    log = Logbook(command="trade", path=str(tmp_path / "t.db"))
    log_plans(log, plans)
    rows = pd.read_sql_query("SELECT symbol, action, rank, score, score_detail FROM decisions", sqlite3.connect(log.path))
    assert list(rows["rank"]) == [1, 2, 3, 4, 5, 6] and rows["score"].notna().all()
    detail = json.loads(rows["score_detail"].iloc[0])
    assert set(detail) == {"inputs", "parts"} and detail["inputs"]["breakout_atr"] == 5.0


def test_unranked_candidates_still_work():
    plans = plan_trades(pd.DataFrame([cand("AAA", 1, 1, 0.05, 1)]), Exposure(0, 0.0, frozenset(), 71_000))
    assert plans[0]["decision"].approved and plans[0]["score_detail"] is None
