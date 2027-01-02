"""
Official company news from the exchange: announcements, and results dates.

Why this exists
---------------
A next-day range built only from past prices does not know that a company
reports tomorrow. Measured over 582 sessions to Dec 2026, such ranges held the
next close 90.6% of the time on ordinary days but 65.5% of the time right after
results. Results dates are public about eight days ahead, so that miss was
avoidable. next_day.py reads them from here.

Announcements are stored for the reader, and as evidence for explaining a miss.

Source
------
NSE's own website, free and without a key. It can refuse automated callers, so
if it does, the exchange's RSS files are used. They carry the same items but
only the newest few, and name the company instead of giving its symbol.

All times here are IST, as the exchange publishes them.

CLI
---
    py -3.13 company_events.py --update
    py -3.13 company_events.py --backfill 2023-01-01   # results dates only
"""
import argparse
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from sqlalchemy import text

from db import get_engine

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Accept": "*/*", "Referer": "https://www.nseindia.com/"}
API = "https://www.nseindia.com/api/"
RSS = "https://nsearchives.nseindia.com/content/RSS/"
IST = timezone(timedelta(hours=5, minutes=30))

LOOKAHEAD_DAYS = 75
IS_RESULTS = re.compile(r"financial result|quarterly result|unaudited|audited", re.I)

SCHEMA = ["""
CREATE TABLE IF NOT EXISTS company_filings (
    ticker     VARCHAR(32)  NOT NULL,
    filed_at   DATETIME     NOT NULL,
    subject    VARCHAR(200) NOT NULL,
    summary    VARCHAR(600) NULL,
    url        VARCHAR(600) NULL,
    created_at DATETIME     NOT NULL,
    PRIMARY KEY (ticker, filed_at, subject)
)
""", """
CREATE TABLE IF NOT EXISTS results_dates (
    ticker       VARCHAR(32) NOT NULL,
    meeting_date DATE        NOT NULL,
    announced_at DATETIME    NOT NULL,
    PRIMARY KEY (ticker, meeting_date),
    KEY idx_meeting (meeting_date)
)
""", """
CREATE TABLE IF NOT EXISTS source_checks (
    source     VARCHAR(32)  NOT NULL PRIMARY KEY,
    checked_at DATETIME     NOT NULL,
    found      INT          NOT NULL,
    detail     VARCHAR(200) NULL
)
"""]


def ensure_schema(engine):
    with engine.begin() as c:
        for stmt in SCHEMA:
            c.execute(text(stmt))


def record_check(engine, source, found, detail=""):
    """Note that a source was reached. The watchdog reads this: a feed that
    quietly stops looks exactly like a quiet day."""
    with engine.begin() as c:
        c.execute(text("DELETE FROM source_checks WHERE source = :s"), {"s": source})
        c.execute(text("INSERT INTO source_checks VALUES (:s, :now, :n, :d)"),
                  {"s": source, "n": int(found), "d": detail[:200],
                   "now": datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)})


# --- FETCH -------------------------------------------------------------------

def _get(url, params=None, tries=3):
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=40)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def _api(path, start, end):
    rows = _get(API + path, {"index": "equities",
                             "from_date": start.strftime("%d-%m-%Y"),
                             "to_date": end.strftime("%d-%m-%Y")}).json()
    if not isinstance(rows, list):
        raise ValueError(f"unexpected answer from {path}")
    return rows


def _rss(name):
    return [{c.tag: (c.text or "").strip() for c in item}
            for item in ET.fromstring(_get(RSS + name).content).iter("item")]


def _when(value):
    return pd.to_datetime(value, format="%d-%b-%Y %H:%M:%S").to_pydatetime()


def plain_name(name):
    name = re.sub(r"[^a-z0-9 ]", " ", str(name).lower().replace("&", " and "))
    return " ".join(w for w in name.split() if w not in ("limited", "ltd", "the"))


BOILERPLATE = re.compile(
    r"^.{0,120}?has (informed|intimated|submitted to) the (stock )?exchanges?\s*(about|regarding|that|,)?\s*", re.I)


def describe(r):
    """What was announced. NSE writes a real summary for some; the rest say only
    "X has informed the Exchange about", which is worth cutting off."""
    words = (r.get("voiceSummary") or r.get("attchmntText") or "").strip()
    words = BOILERPLATE.sub("", words)
    words = words[:1].upper() + words[1:]
    if len(words) > 300:
        words = words[:300].rsplit(" ", 1)[0] + "…"
    return words or None


def parse_filings(rows):
    out = []
    for r in rows:
        try:
            out.append({"symbol": r["symbol"], "filed_at": _when(r["an_dt"]),
                        "subject": (r.get("desc") or "Announcement")[:200],
                        "summary": describe(r),
                        "url": (r.get("attchmntFile") or "")[:600] or None})
        except (KeyError, ValueError, TypeError):
            continue
    return out


def parse_meetings(rows):
    """Only meetings called to approve results."""
    out = []
    for r in rows:
        try:
            if IS_RESULTS.search(f"{r.get('bm_purpose') or ''} {r.get('bm_desc') or ''}"):
                out.append({"symbol": r["bm_symbol"],
                            "meeting_date": pd.to_datetime(r["bm_date"], format="%d-%b-%Y").date(),
                            "announced_at": _when(r["bm_timestamp"])})
        except (KeyError, ValueError, TypeError):
            continue
    return out


def fetch_filings(start, end, symbol_of):
    try:
        return parse_filings(_api("corporate-announcements", start, end)), "api"
    except (requests.RequestException, ValueError) as e:
        print(f"   NSE API refused ({type(e).__name__}); using RSS")
    out = []
    for r in _rss("Online_announcements.xml"):
        symbol = symbol_of.get(plain_name(r.get("title")))
        if symbol:
            body, _, subject = r.get("description", "").partition("|SUBJECT:")
            out.append({"symbol": symbol, "filed_at": _when(r["pubDate"]),
                        "subject": subject.strip()[:200] or "Announcement",
                        "summary": describe({"attchmntText": body}),
                        "url": r.get("link", "")[:600] or None})
    return out, "rss"


def fetch_meetings(start, end, symbol_of):
    try:
        return parse_meetings(_api("corporate-board-meetings", start, end)), "api"
    except (requests.RequestException, ValueError) as e:
        print(f"   NSE API refused ({type(e).__name__}); using RSS")
    rows = []
    for r in _rss("Board_Meetings.xml"):
        purpose, _, when = r.get("description", "").partition("|Meeting Date:")
        rows.append({"bm_symbol": symbol_of.get(plain_name(r.get("title"))),
                     "bm_purpose": purpose, "bm_date": when.strip(),
                     "bm_timestamp": r.get("pubDate")})
    return parse_meetings([r for r in rows if r["bm_symbol"]]), "rss"


# --- STORE -------------------------------------------------------------------

def _universe(engine):
    with engine.connect() as c:
        rows = c.execute(text("SELECT ticker, company_name FROM ticker_registry "
                              "WHERE is_active = 1")).fetchall()
    return ({t for t, _ in rows},
            {plain_name(n): t.removesuffix(".NS") for t, n in rows if n})


def _insert(engine, table, rows, universe, refresh=None):
    """The first version of a row stands, so `announced_at` is the date the
    market first knew, not the date of a later reminder. `refresh` names a
    column that may be updated: NSE adds its summaries some time later."""
    rows = [{"ticker": r["symbol"] + ".NS", **{k: v for k, v in r.items() if k != "symbol"}}
            for r in rows if r["symbol"] + ".NS" in universe]
    if rows:
        cols = list(rows[0])
        with engine.begin() as c:
            c.execute(text(
                f"INSERT {'' if refresh else 'IGNORE '}INTO {table} ({', '.join(cols)}) "
                f"VALUES ({', '.join(':' + k for k in cols)})"
                + (f" ON DUPLICATE KEY UPDATE {refresh} = VALUES({refresh})" if refresh else "")),
                rows)
    return len(rows)


def store_meetings(engine, rows, universe):
    return _insert(engine, "results_dates",
                   sorted(rows, key=lambda r: r["announced_at"]), universe)


def update(engine):
    """Recent announcements and upcoming results dates. Never raises: losing a
    day of this is not worth losing the night's prices and ranges."""
    ensure_schema(engine)
    universe, symbol_of = _universe(engine)
    today = datetime.now(IST).date()

    with engine.connect() as c:
        last = c.execute(text("SELECT MAX(filed_at) FROM company_filings")).scalar()
    start = max(today - timedelta(days=10),
                pd.Timestamp(last).date() - timedelta(days=1)) if last else today - timedelta(days=5)
    try:
        rows, via = fetch_filings(start, today, symbol_of)
        now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
        n = _insert(engine, "company_filings", [{**r, "created_at": now} for r in rows],
                    universe, refresh="summary")
        record_check(engine, "filings", n, f"{via}, since {start}")
        print(f"[filings] {n} announcements from our stocks since {start} (via {via})")
    except Exception as e:
        print(f"[filings] FAILED: {type(e).__name__}: {str(e)[:200]}")

    try:
        rows, via = fetch_meetings(today - timedelta(days=5),
                                   today + timedelta(days=LOOKAHEAD_DAYS), symbol_of)
        n = store_meetings(engine, rows, universe)
        # The RSS file is emptied overnight and never lists the weeks ahead, so an
        # answer from it is not proof that we know the coming results dates.
        # Leaving the last full check's time alone lets the watchdog notice.
        if via == "api":
            record_check(engine, "results_dates", n, via)
        print(f"[results] {n} results dates, past week and ahead (via {via})")
    except Exception as e:
        print(f"[results] FAILED: {type(e).__name__}: {str(e)[:200]}")


def backfill(engine, since):
    """Past results dates, which the range model learns their effect from."""
    ensure_schema(engine)
    universe, _ = _universe(engine)
    today = datetime.now(IST).date()
    total = 0
    for a in pd.date_range(since, today, freq="QS"):
        b = a + pd.offsets.QuarterEnd(0)
        rows = parse_meetings(_api("corporate-board-meetings", a, b))
        n = store_meetings(engine, rows, universe)
        total += n
        print(f"   {a.date()}  {n}")
        time.sleep(0.5)
    print(f"[results] {total} past results dates")


# --- READ --------------------------------------------------------------------

def load_results(engine, since):
    return pd.read_sql(text("SELECT ticker, meeting_date, announced_at "
                            "FROM results_dates WHERE meeting_date >= :s"),
                       engine, params={"s": since})


def recent_filings(conn, ticker, limit=5):
    return [dict(r) for r in conn.execute(text("""
        SELECT subject, summary, url, filed_at
          FROM company_filings WHERE ticker = :t
         ORDER BY filed_at DESC LIMIT :n"""), {"t": ticker, "n": limit}).mappings()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="NSE announcements and results dates")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--backfill", metavar="YYYY-MM-DD")
    args = ap.parse_args()
    if args.backfill:
        backfill(get_engine(), args.backfill)
    if args.update:
        update(get_engine())
    if not (args.update or args.backfill):
        ap.print_help()
