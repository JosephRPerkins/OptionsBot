"""Order trade candidates best-first, so the limits keep the strongest ones.

Before this, candidates were taken in alphabetical order. The score is deliberately simple and
transparent; it is logged with every decision so the analysis can test whether higher-ranked
picks actually did better.
"""
import json

import numpy as np
import pandas as pd

from .config import RANK, RankSettings

# component -> (column, higher is better?)
PARTS = {
    "breakout": ("breakout_atr", True),
    "rel_volume": ("rel_volume", True),
    "spread": ("spread_pct", False),
    "iv_rv": ("iv_rv", False),
}


def breakout_atr(side: str, price, prior_high, prior_low, atr_pct):
    """Distance past the breakout level, in ATRs (positive = further through it)."""
    try:
        atr = float(atr_pct) * float(price)
        if not np.isfinite(atr) or atr <= 0:
            return None
        edge = float(price) - float(prior_high) if side == "call" else float(prior_low) - float(price)
        return edge / atr
    except (TypeError, ValueError):
        return None


def rank_candidates(c: pd.DataFrame, rs: RankSettings = RANK) -> pd.DataFrame:
    """Add score (0-1), rank (1 = best) and one 0-1 column per part; sort best first.

    A part is scored by its percentile among this run's candidates; a missing value scores 0.5
    (neutral), so a gap in the data neither helps nor hurts."""
    if c.empty:
        return c.assign(score=pd.Series(dtype=float), rank=pd.Series(dtype=int))
    c = c.copy()
    weights = {"breakout": rs.w_breakout, "rel_volume": rs.w_rel_volume, "spread": rs.w_spread, "iv_rv": rs.w_iv_rv}
    total = sum(weights.values()) or 1.0
    score = pd.Series(0.0, index=c.index)
    for part, (col, higher) in PARTS.items():
        vals = pd.to_numeric(c[col], errors="coerce") if col in c else pd.Series(np.nan, index=c.index)
        pct = vals.rank(pct=True, ascending=higher) if vals.notna().sum() > 1 else pd.Series(np.nan, index=c.index)
        pct = pct.where(vals.notna(), np.nan).fillna(0.5)
        if vals.notna().sum() == 1:
            pct = pd.Series(0.5, index=c.index)
        c[f"score_{part}"] = pct.round(3)
        score += weights[part] * pct
    c["score"] = (score / total).round(3)
    c = c.sort_values(["score", "symbol"], ascending=[False, True]).reset_index(drop=True)
    c["rank"] = np.arange(1, len(c) + 1)
    return c


def score_detail(row) -> str:
    """The raw inputs and the 0-1 part scores behind a candidate's score, as JSON for the logbook."""
    def clean(v):
        try:
            v = float(v)
            return round(v, 4) if np.isfinite(v) else None
        except (TypeError, ValueError):
            return None
    raw = {col: clean(row.get(col)) for col, _ in PARTS.values()}
    parts = {p: clean(row.get(f"score_{p}")) for p in PARTS}
    return json.dumps({"inputs": raw, "parts": parts})
