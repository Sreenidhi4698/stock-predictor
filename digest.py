"""
Daily digest — what, if anything, needs your attention today.

The design rule
---------------
Most days nothing happened. The ranking is built on 12-month momentum, which by
construction barely moves overnight, so a feed that manufactures an item every
day trains you to ignore it within a fortnight.

This stays quiet by default and speaks only when something actually changed:
an exit rule fired on a holding, a thesis you bought on stopped being true,
predictions matured and got scored for the first time, or the nightly job
failed. On the many days none of that happened it says so plainly, which is
information rather than the absence of it.

Items carry a severity so the interface can lead with what matters:
    action   something is asking you to decide
    info     worth knowing, no decision needed
    ok       the quiet state
"""

import os
import sys
from datetime import date, datetime, timedelta

from sqlalchemy import create_engine, text

import exits as ex
import thesis as th

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from db import get_engine, database_url  # noqa: E402

RECENT_DAYS = 3          # a resolution counts as "new" for this long





def _item(kind, severity, title, detail, ticker=None, href=None):
    return {"kind": kind, "severity": severity, "title": title,
            "detail": detail, "ticker": ticker, "href": href}


# --- individual checks -------------------------------------------------------

def _pipeline_health(conn):
    """Did last night's job run, and is the data fresh enough to trust?"""
    items = []
    row = conn.execute(text("""
        SELECT run_id, MIN(started_at) started, SUM(status='failed') failed,
               COUNT(*) stages
          FROM pipeline_runs GROUP BY run_id ORDER BY started DESC LIMIT 1
    """)).mappings().fetchone()

    if not row:
        return [_item("pipeline", "info", "No pipeline runs recorded",
                      "Run py -3.13 run_pipeline.py to populate the engine.")]

    if row["failed"]:
        failed = conn.execute(text(
            "SELECT stage FROM pipeline_runs WHERE run_id=:r AND status='failed'"),
            {"r": row["run_id"]}).fetchall()
        items.append(_item(
            "pipeline", "action", "Last pipeline run failed",
            f"Stage {', '.join(f[0] for f in failed)} failed on "
            f"{row['started']:%d %b}. Later stages were skipped, so the data "
            f"below may be stale."))

    latest = conn.execute(text("SELECT MAX(date) FROM daily_stock_data")).scalar()
    if latest:
        age = 0
        cur = latest
        while cur < date.today():
            cur += timedelta(days=1)
            if cur.weekday() < 5:
                age += 1
        if age > 3:
            items.append(_item(
                "pipeline", "action", f"Data is {age} trading days old",
                f"Latest bar is {latest}. The nightly job may not be running."))
    return items


def _new_resolutions(conn):
    """Predictions whose horizon matured recently — the honest scorecard moving."""
    items = []
    row = conn.execute(text("""
        SELECT COUNT(*) n, MAX(resolved_on) latest,
               AVG(direction_correct) hit, AVG(abs_error) mae
          FROM prediction_log
         WHERE resolved_on IS NOT NULL
           AND resolved_on >= DATE_SUB(CURDATE(), INTERVAL :d DAY)
    """), {"d": RECENT_DAYS}).mappings().fetchone()

    if row and row["n"]:
        total = conn.execute(text(
            "SELECT COUNT(*) FROM prediction_log WHERE resolved_on IS NOT NULL")).scalar()
        first = total == row["n"]
        items.append(_item(
            "scorecard", "info",
            ("First longer-range guesses checked" if first
             else f"{row['n']} longer-range guesses checked"),
            f"These guess whether a stock will be higher or lower after 7 or 30 "
            f"trading days. {row['hit']*100:.0f} in 100 were right (a coin flip "
            f"gets 50). {total:,} checked so far.",
            href="/learn"))
    else:
        pending = conn.execute(text(
            "SELECT COUNT(*) FROM prediction_log WHERE resolved_on IS NULL")).scalar()
        resolved = conn.execute(text(
            "SELECT COUNT(*) FROM prediction_log WHERE resolved_on IS NOT NULL")).scalar()
        if pending and not resolved:
            # Base the estimate on the largest recent batch, not on MIN(made_on):
            # a single stranded call from a delisted ticker would otherwise make
            # the wait look months longer than it is.
            row = conn.execute(text("""
                SELECT made_on, COUNT(*) n FROM prediction_log
                 WHERE resolved_on IS NULL AND horizon_days = 7
                 GROUP BY made_on ORDER BY n DESC, made_on ASC LIMIT 1
            """)).mappings().fetchone()
            when = row["made_on"] if row else None
            items.append(_item(
                "scorecard", "ok", "No predictions have matured yet",
                f"{pending:,} calls are waiting."
                + (f" The largest batch was made on {when}; its 7-day results "
                   f"are due about nine trading days later." if when else "")))
    return items


def _range_result(conn):
    """How the newest graded next-day ranges did against their 90% goal."""
    row = conn.execute(text("""
        SELECT target_date, COUNT(*) n, AVG(inside) cov FROM next_day_forecasts
         WHERE target_date = (SELECT MAX(target_date) FROM next_day_forecasts)
         GROUP BY target_date""")).mappings().fetchone()
    if not row:
        return []
    cov = float(row["cov"])
    return [_item(
        "scorecard", "info", f"{cov:.0%} of prices landed in their predicted range",
        f"We compared {row['n']} ranges with the real closing prices on {row['target_date']:%d %b}. "
        + ("The goal is 90%." if cov >= 0.8 else
           "The goal is 90%. A day this far below it means the whole market "
           "moved more than usual."),
        href="/")]


def _holdings_alerts(engine, conn):
    """Exit rules and broken theses on what you actually own."""
    items = []
    try:
        rows = ex.check_positions(engine)
    except Exception:
        return items

    for p in rows:
        if p["verdict"] == "EXIT":
            reasons = ", ".join(s["rule"] for s in p["signals"]
                                if s["severity"] == "EXIT")
            items.append(_item(
                "exit", "action", f"{p['ticker'].replace('.NS','')} — sell signal",
                f"{reasons}. Up {p['gain_pct']*100:+.1f}% from your cost."
                + (f" {p['tax_note']}" if p["tax_note"] else ""),
                ticker=p["ticker"], href=f"/stock/{p['ticker']}"))
        elif p["verdict"] == "WARN":
            reasons = ", ".join(s["rule"] for s in p["signals"])
            items.append(_item(
                "exit", "info", f"{p['ticker'].replace('.NS','')} — watch",
                f"{reasons}.", ticker=p["ticker"], href=f"/stock/{p['ticker']}"))

        # A broken falsifier means the reason for owning it stopped being true.
        try:
            chk = th.check_falsifiers(engine, p["ticker"])
        except Exception:
            chk = None
        if chk and chk["broken_count"]:
            broken = [c["text"] for c in chk["checks"] if c["broken"]]
            items.append(_item(
                "thesis", "action",
                f"{p['ticker'].replace('.NS','')} — the case has broken",
                broken[0], ticker=p["ticker"], href=f"/stock/{p['ticker']}"))
    return items


def _rank_moves(conn):
    """Meaningful movement only: entering or leaving the strongest decile."""
    items = []
    dates = [r[0] for r in conn.execute(text(
        "SELECT DISTINCT as_of FROM stock_rankings WHERE horizon_days=30 "
        "ORDER BY as_of DESC LIMIT 2")).fetchall()]
    if len(dates) < 2:
        return items
    now, prev = dates

    moves = conn.execute(text("""
        SELECT a.ticker, b.decile AS was, a.decile AS now_dec
          FROM stock_rankings a
          JOIN stock_rankings b
            ON b.ticker=a.ticker AND b.horizon_days=30 AND b.as_of=:prev
         WHERE a.horizon_days=30 AND a.as_of=:now
           AND ((a.decile=10 AND b.decile<10) OR (a.decile<10 AND b.decile=10))
    """), {"now": now, "prev": prev}).mappings().fetchall()

    entered = [m["ticker"] for m in moves if m["now_dec"] == 10]
    left = [m["ticker"] for m in moves if m["was"] == 10]

    if entered:
        items.append(_item(
            "ranking", "info", f"{len(entered)} joined the strongest group",
            ", ".join(t.replace(".NS", "") for t in entered[:8])
            + (f" and {len(entered)-8} more" if len(entered) > 8 else ""),
            href="/screener"))
    if left:
        items.append(_item(
            "ranking", "info", f"{len(left)} left the strongest group",
            ", ".join(t.replace(".NS", "") for t in left[:8])
            + (f" and {len(left)-8} more" if len(left) > 8 else ""),
            href="/screener"))
    return items


# --- assembly ----------------------------------------------------------------

def build(engine, include_holdings=False):
    """Assemble the digest.

    Holdings are left out unless asked for, so a caller that forgets to think
    about privacy gets the public version.
    """
    items = []
    with engine.connect() as conn:
        latest_bar = conn.execute(text("SELECT MAX(date) FROM daily_stock_data")).scalar()
        held = None
        if include_holdings:
            held = int(conn.execute(text(
                "SELECT COUNT(DISTINCT ticker) FROM portfolio_transactions")).scalar() or 0)

        items += _pipeline_health(conn)
        items += _range_result(conn)
        items += _new_resolutions(conn)
        items += _rank_moves(conn)

        if include_holdings:
            items += _holdings_alerts(engine, conn)

    order = {"action": 0, "info": 1, "ok": 2}
    items.sort(key=lambda i: order.get(i["severity"], 3))

    actions = [i for i in items if i["severity"] == "action"]
    return {
        "as_of": str(latest_bar) if latest_bar else None,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "needs_attention": len(actions),
        "items": items,
        "quiet": not actions,
        # None means "not shown to this caller", which is not the same as 0.
        "tracking_positions": held,
    }


if __name__ == "__main__":
    # GitHub Actions logs are public now that the repository is.
    d = build(get_engine(), include_holdings=not ex.LOGS_ARE_PUBLIC)
    print()
    print("=" * 64)
    print(f" TODAY — data to {d['as_of']}")
    print("=" * 64)
    if d["quiet"]:
        print("\n  Nothing needs your attention.\n")
    for i in d["items"]:
        print(f"\n  [{i['severity'].upper():<6}] {i['title']}")
        print(f"           {i['detail']}")
    print()
