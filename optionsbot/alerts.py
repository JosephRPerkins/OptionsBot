"""Telegram alerts. One-way and optional: the bot only sends messages and never reads any.

Turn on by setting TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in the environment (see the README).
Without them alerts are simply off and nothing else changes. A failed send prints a warning and
never stops a run. The token is never printed or logged.

What is sent
    trade      orders sent (or, if notify_dry_run, what a dry run would buy), and any order that failed
    manage     sells and cancels sent, and any that failed or could not be sent
    followup   one summary after the end-of-day follow-up, which doubles as a sign the bot ran
    errors     a run that crashed

Messages are built from the logbook, so they say exactly what was recorded.
"""
import json
import os
import sqlite3
import urllib.error
import urllib.request
from datetime import date
from typing import Callable, Dict, List, Optional

import pandas as pd

from .analysis import option_side, reject_categories
from .config import ALERTS, AlertSettings
from .exits import expiry_of
from .risk import underlying_of

Transport = Callable[[str, dict], dict]


# ---- sending ------------------------------------------------------------------------
def _telegram_post(url: str, payload: dict, timeout: int = 10) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:   # Telegram explains itself in the body, e.g. a wrong token
        try:
            detail = json.loads(e.read().decode()).get("description", "")
        except Exception:
            detail = ""
        raise RuntimeError(f"Telegram replied {e.code}: {detail or e.reason}") from None


def _split(text: str, limit: int) -> List[str]:
    """Break text into pieces under limit characters, on line boundaries where possible."""
    parts, current = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            if current:
                parts.append(current)
                current = ""
            parts.append(line[:limit])
            line = line[limit:]
        if current and len(current) + 1 + len(line) > limit:
            parts.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        parts.append(current)
    return parts


class Notifier:
    MAX_LEN = 4000   # Telegram's limit is 4096

    def __init__(self, token: Optional[str], chat_id: Optional[str], transport: Transport = _telegram_post):
        self.token = (token or "").strip()
        self.chat_id = (chat_id or "").strip()
        self.transport = transport

    @classmethod
    def from_env(cls) -> "Notifier":
        return cls(os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID"))

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str) -> bool:
        """Send a plain-text message. Returns True on success; never raises."""
        if not self.enabled or not text:
            return False
        ok = True
        for part in _split(text, self.MAX_LEN):
            try:
                reply = self.transport(
                    f"https://api.telegram.org/bot{self.token}/sendMessage",
                    {"chat_id": self.chat_id, "text": part, "disable_web_page_preview": True})
                if isinstance(reply, dict) and reply.get("ok") is False:
                    raise RuntimeError(reply.get("description", "Telegram refused the message"))
            except Exception as e:
                print(f"WARNING: could not send Telegram alert: {str(e).replace(self.token, '***')}")
                ok = False
        return ok


# ---- wording ------------------------------------------------------------------------
def _title(paper: bool = True) -> str:
    return f"OptionsBot ({'paper' if paper else 'LIVE'})"


def describe_contract(contract: str) -> str:
    """AAPL260116C00150000 -> 'AAPL 16 Jan 26 $150 call'."""
    under, expiry, side = underlying_of(contract), expiry_of(contract), option_side(contract)
    if not (under and expiry and side):
        return str(contract)
    return f"{under} {expiry.day} {expiry:%b %y} ${int(contract[-8:]) / 1000:g} {side}"


def _failed(df: pd.DataFrame) -> pd.Series:
    return df["reason"].fillna("").str.contains("failed")


def _money(x: float) -> str:
    return f"{'+' if x >= 0 else '-'}${abs(x):,.0f}"


def _pct(x: float) -> str:
    return f"{x:+.0%}"


def _read(db_path: str, sql: str, params: tuple = ()) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()


def decisions_for_run(db_path: str, run_id: str) -> pd.DataFrame:
    return _read(db_path, "SELECT * FROM decisions WHERE run_id = ? ORDER BY id", (run_id,))


def _selected_context(db_path: str, run_id: str) -> Dict[str, dict]:
    c = _read(db_path, "SELECT contract, dte, delta, iv, spread_pct FROM contract_candidates "
                       "WHERE run_id = ? AND status = 'selected'", (run_id,))
    return {r["contract"]: r for r in c.to_dict("records")}


# ---- trade and manage alerts --------------------------------------------------------
def format_trade_alert(decisions: pd.DataFrame, context: Dict[str, dict], dry_run: bool,
                       paper: bool = True, settings: AlertSettings = ALERTS) -> Optional[str]:
    """The alert for a trade run, or None when there is nothing worth sending."""
    if decisions.empty or not settings.notify_orders:
        return None
    buys = decisions[decisions["action"] == "BUY"]
    failed = buys[_failed(buys)]
    sent = buys[(buys["submitted"] == 1) & ~_failed(buys)]
    planned = buys[(buys["submitted"] != 1) & ~_failed(buys)] if dry_run and settings.notify_dry_run else buys.iloc[0:0]
    if sent.empty and failed.empty and planned.empty:
        return None

    n_cands = int(decisions["action"].isin(["BUY", "IGNORE"]).sum())

    def line(r, verb):
        ctx = context.get(r["contract"], {})
        bits = []
        if pd.notna(r.get("rank")) and pd.notna(r.get("score")):
            bits.append(f"rank {int(r['rank'])} of {n_cands} (score {r['score']:.2f})")
        if pd.notna(ctx.get("dte")):
            bits.append(f"{int(ctx['dte'])} DTE")
        if pd.notna(ctx.get("delta")):
            bits.append(f"delta {ctx['delta']:.2f}")
        if pd.notna(ctx.get("iv")):
            bits.append(f"IV {ctx['iv']:.0%}")
        if pd.notna(ctx.get("spread_pct")):
            bits.append(f"spread {ctx['spread_pct']:.1%}")
        text = (f"{verb} {describe_contract(r['contract'])}  x{r['qty']:g} @ {r['limit_price']:.2f}"
                f"  (premium ${r['premium']:,.0f})")
        return text + (f"\n    {' · '.join(bits)}" if bits else "")

    lines = []
    if not sent.empty:
        lines += [f"BOUGHT (order sent)"] + [line(r, "BUY") for r in sent.to_dict("records")]
    if not planned.empty:
        lines += ["WOULD BUY (dry run, nothing sent)"] + [line(r, "BUY") for r in planned.to_dict("records")]
    if not failed.empty:
        lines += ["ORDER FAILED (check the account)"] + [
            f"{describe_contract(r['contract'])}: {r['reason']}" for r in failed.to_dict("records")]

    ignored = decisions[decisions["action"] == "IGNORE"]
    if not ignored.empty:
        shown = [f"{r['symbol']}: {r['reason']}" for r in ignored.head(4).to_dict("records")]
        more = f" (+{len(ignored) - 4} more)" if len(ignored) > 4 else ""
        lines += ["", f"Also passed over {len(ignored)}: " + "; ".join(shown) + more]

    icon = "⚠️" if not failed.empty else ("🟢" if not sent.empty else "🧪")
    return f"{icon} {_title(paper)}\n" + "\n".join(lines)


def format_manage_alert(decisions: pd.DataFrame, dry_run: bool, paper: bool = True,
                        settings: AlertSettings = ALERTS) -> Optional[str]:
    """The alert for a manage run (sells and cancels), or None when there is nothing to say."""
    if decisions.empty or not settings.notify_orders:
        return None
    acts = decisions[decisions["action"].isin(["SELL", "CANCEL"])]
    if acts.empty:
        return None
    problem = acts[_failed(acts) | ((acts["submitted"] != 1) & (not dry_run))]
    done = acts[(acts["submitted"] == 1) & ~_failed(acts)]
    planned = acts[(acts["submitted"] != 1) & ~_failed(acts)] if dry_run and settings.notify_dry_run else acts.iloc[0:0]
    if done.empty and problem.empty and planned.empty:
        return None

    def line(r, verb):
        price = f" @ {r['limit_price']:.2f}" if pd.notna(r["limit_price"]) and r["limit_price"] else ""
        return f"{verb} {describe_contract(r['contract'])}  x{r['qty']:g}{price}\n    {r['reason']}"

    lines = []
    for r in done.to_dict("records"):
        lines.append(line(r, "SELL" if r["action"] == "SELL" else "CANCELLED"))
    for r in planned.to_dict("records"):
        lines.append(line(r, "WOULD SELL" if r["action"] == "SELL" else "WOULD CANCEL"))
    if not problem.empty:
        lines += ["NOT SENT (check the account)"] + [line(r, r["action"]) for r in problem.to_dict("records")]
    icon = "⚠️" if not problem.empty else ("🔴" if (done["action"] == "SELL").any() else "ℹ️")
    return f"{icon} {_title(paper)}\n" + "\n".join(lines)


# ---- daily summary ------------------------------------------------------------------
def format_daily_summary(db_path: str, day: date, paper: bool = True,
                         counts: Optional[dict] = None) -> str:
    """One message summarising the day, from the logbook."""
    d = day.isoformat()
    scans = _read(db_path, "SELECT s.symbol, s.signal, s.contract_result FROM underlying_scans s "
                           "JOIN runs r ON r.run_id = s.run_id WHERE r.run_date = ?", (d,))
    dec = _read(db_path, "SELECT d.* FROM decisions d JOIN runs r ON r.run_id = d.run_id "
                         "WHERE r.run_date = ?", (d,))
    pos = _read(db_path, "SELECT p.*, r.started_at AS run_started FROM position_snapshots p "
                         "JOIN runs r ON r.run_id = p.run_id WHERE r.run_date = ?", (d,))
    fol = _read(db_path, "SELECT status, role, settle_value FROM contract_followups "
                         "WHERE followup_date = ?", (d,))
    acct = _read(db_path, "SELECT a.equity, a.cash, a.buying_power FROM account_snapshots a JOIN runs r ON r.run_id = a.run_id "
                          "WHERE r.run_date = ? ORDER BY a.ts DESC, a.id DESC LIMIT 1", (d,))

    lines = [f"📊 {_title(paper)} — {day:%a} {day.day} {day:%b}"]

    if scans.empty:
        lines.append("Scan: none today")
    else:
        sel = scans["contract_result"].fillna("").str.startswith("selected")
        lines.append(f"Scan: {scans['symbol'].nunique()} symbols, "
                     f"{scans.loc[scans['signal'].notna(), 'symbol'].nunique()} with a signal, "
                     f"{scans.loc[sel, 'symbol'].nunique()} with a contract picked")

    if not dec.empty:
        ok = ~_failed(dec)
        n = lambda a, sub=None: int(((dec["action"] == a) & ok & ((dec["submitted"] == sub) if sub is not None else True)).sum())
        parts = [f"bought {n('BUY', 1)}", f"sold {n('SELL', 1)}", f"cancelled {n('CANCEL', 1)}",
                 f"passed over {n('IGNORE')}"]
        planned = n("BUY", 0)
        if planned:
            parts.append(f"{planned} would-buy (dry run)")
        lines.append("Orders: " + " · ".join(parts))
        bad = dec[_failed(dec) | (dec["action"].isin(["SELL", "CANCEL"]) & (dec["submitted"] != 1) & (dec["run_id"].isin(
            dec.loc[dec["submitted"] == 1, "run_id"])))]
        if not bad.empty:
            lines.append(f"⚠️ {len(bad)} order(s) failed or were not sent; see the logbook")

    if not pos.empty:
        last = pos[pos["run_started"] == pos["run_started"].max()]
        cost = float((last["avg_entry"] * last["qty"] * 100).sum())
        pl = float(last["unrealized_pl"].sum())
        head = f"Open positions: {len(last)}, unrealised {_money(pl)}"
        if cost > 0:
            head += f" ({_pct(pl / cost)})"
        lines.append(head)
        for r in last.sort_values("unrealized_plpc", ascending=False).head(6).to_dict("records"):
            lines.append(f"  {describe_contract(r['contract'])} x{r['qty']:g}: {_pct(r['unrealized_plpc'])}"
                         + (f", {int(r['dte'])} DTE" if pd.notna(r["dte"]) else ""))

    if not fol.empty:
        expired = fol[fol["status"] == "expired"]
        text = f"Follow-ups: {len(fol)} contracts re-priced"
        if not expired.empty:
            text += f" ({len(expired)} expired, {int((expired['settle_value'] == 0).sum())} worthless)"
        lines.append(text)
    if counts and (counts.get("not_fetched") or counts.get("no_quote")):
        lines.append(f"⚠️ {counts.get('not_fetched', 0)} contracts could not be re-priced (will retry tomorrow) "
                     f"and {counts.get('no_quote', 0)} had no usable quote")

    lines += _research_lines(db_path, d)

    if not acct.empty and pd.notna(acct.iloc[0]["equity"]):
        a = acct.iloc[0]
        bits = [f"Equity ${a['equity']:,.0f}"]
        if pd.notna(a["cash"]):
            bits.append(f"cash ${a['cash']:,.0f}")
        if pd.notna(a["buying_power"]):
            bits.append(f"buying power ${a['buying_power']:,.0f}")
        lines.append(" · ".join(bits))
    if len(lines) == 2 and lines[1].startswith("Scan: none"):
        lines.append("Nothing recorded today.")
    return "\n".join(lines)


def _research_lines(db_path: str, d: str) -> list:
    """Closed trades, the shadow scan and market context for the day, if they were collected."""
    out = []
    try:
        ct = _read(db_path, "SELECT pnl FROM closed_trades WHERE exit_kind != 'open' AND substr(exit_time, 1, 10) = ?", (d,))
        if not ct.empty:
            out.append(f"Closed today: {len(ct)} trade(s), realised {_money(float(ct['pnl'].fillna(0).sum()))}")
        sh = _read(db_path, "SELECT breakout_side, close, would_trade FROM shadow_signals WHERE date = ?", (d,))
        if not sh.empty:
            calls, puts = int((sh["breakout_side"] == "call").sum()), int((sh["breakout_side"] == "put").sum())
            cheap = int((sh["breakout_side"].notna() & (sh["close"] < 10)).sum())
            samp = _read(db_path, "SELECT COUNT(*) AS n FROM contract_candidates c JOIN runs r ON r.run_id = c.run_id "
                                  "WHERE r.run_date = ? AND c.status = 'sample'", (d,))["n"].iloc[0]
            out.append(f"Research: {len(sh):,} stocks · {calls} call / {puts} put breakouts "
                       f"({cheap} under $10, {int(sh['would_trade'].fillna(0).sum())} tradable) · {int(samp)} options sampled")
        mc = _read(db_path, "SELECT spy_ret_1d, pct_above_sma50 FROM market_context WHERE date = ?", (d,))
        if not mc.empty:
            bits = []
            if pd.notna(mc["spy_ret_1d"].iloc[0]):
                bits.append(f"SPY {mc['spy_ret_1d'].iloc[0]:+.1%}")
            if pd.notna(mc["pct_above_sma50"].iloc[0]):
                bits.append(f"{mc['pct_above_sma50'].iloc[0]:.0%} of stocks above 50-day")
            if bits:
                out.append("Market: " + " · ".join(bits))
    except Exception as e:
        out.append(f"(research summary unavailable: {type(e).__name__})")
    return out


def format_error(command: str, error: str, run_id: Optional[str] = None, paper: bool = True) -> str:
    text = " ".join(str(error).split())[:500]
    return f"❌ {_title(paper)}: '{command}' failed\n{text}" + (f"\nrun {run_id}" if run_id else "")


# ---- entry points used by the commands ----------------------------------------------
def _warn(what: str, e: Exception) -> None:
    print(f"WARNING: could not prepare the {what} alert: {e}")


def send_run_alert(notifier: Notifier, db_path: str, run_id: str, command: str, submit: bool,
                   paper: bool = True, settings: AlertSettings = ALERTS) -> Optional[str]:
    """Alert for a finished trade or manage run. Returns the text sent, or None."""
    if not notifier.enabled or command not in ("trade", "manage"):
        return None
    try:
        dec = decisions_for_run(db_path, run_id)
        text = (format_trade_alert(dec, _selected_context(db_path, run_id), not submit, paper, settings)
                if command == "trade" else format_manage_alert(dec, not submit, paper, settings))
    except Exception as e:
        _warn(command, e)
        return None
    if text:
        notifier.send(text)
    return text


def send_daily_summary(notifier: Notifier, db_path: str, day: date, paper: bool = True,
                       counts: Optional[dict] = None, settings: AlertSettings = ALERTS) -> Optional[str]:
    if not notifier.enabled or not settings.notify_daily_summary:
        return None
    try:
        text = format_daily_summary(db_path, day, paper, counts)
    except Exception as e:
        _warn("daily summary", e)
        return None
    notifier.send(text)
    return text


def send_error(notifier: Notifier, command: str, error: Exception, run_id: Optional[str] = None,
               paper: bool = True, settings: AlertSettings = ALERTS) -> Optional[str]:
    if not notifier.enabled or not settings.notify_errors:
        return None
    text = format_error(command, f"{type(error).__name__}: {error}", run_id, paper)
    notifier.send(text.replace(notifier.token, "***"))
    return text


def send_test(notifier: Notifier) -> bool:
    """Send a test message and say what happened. Used by `python -m optionsbot alert-test`."""
    if not notifier.enabled:
        print("Telegram alerts are off. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (see the README).")
        return False
    ok = notifier.send("✅ OptionsBot test message: Telegram alerts are working.")
    print("Test message sent. Check Telegram." if ok else "Could not send the test message; see the warning above.")
    return ok
