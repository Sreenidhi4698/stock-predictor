"""
NSE bhavcopy ingestion — the point-in-time universe.

The problem this solves
-----------------------
`seed_registry.py` seeds from TODAY'S NIFTY 500 and then downloads five years of
history for those names. Every stock in the training set therefore survived into
today's index. The model's most reliable lesson becomes "stocks go up", and
momentum — the factor the production signal is built on — is the one most
inflated by that bias.

NSE publishes a daily bhavcopy listing every security that actually traded that
day, free, back years. That is a genuine point-in-time universe: it contains the
names that later delisted, got acquired, or fell out of the index, because on
that date they were really there.

Row counts make the gap visible on their own: ~2,000 symbols traded in 2020
against ~3,460 today, while our registry holds 503.

What it stores
--------------
A lean panel — date, symbol, close, volume, turnover, delivery percentage — for
SERIES='EQ' only. Enough to reconstruct an honest universe and compute momentum
for names the registry never knew about.

CLI
---
    py -3.13 bhavcopy.py --backfill 2021-09-01 2026-08-31
    py -3.13 bhavcopy.py --date 2026-08-28
    py -3.13 bhavcopy.py --gap            # measure the survivorship gap
"""

import argparse
import io as _io
import os
import sys
import time
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests
from sqlalchemy import create_engine, text

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from db import get_engine, database_url  # noqa: E402

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

REQUEST_DELAY = 0.35





SCHEMA = """
CREATE TABLE IF NOT EXISTS nse_universe (
    trade_date  DATE          NOT NULL,
    symbol      VARCHAR(32)   NOT NULL,
    series      VARCHAR(8)    NOT NULL,
    prev_close  DOUBLE        NULL,
    open_price  DOUBLE        NULL,
    high_price  DOUBLE        NULL,
    low_price   DOUBLE        NULL,
    close_price DOUBLE        NULL,
    volume      BIGINT        NULL,
    turnover    DOUBLE        NULL,
    deliv_pct   DOUBLE        NULL,
    PRIMARY KEY (trade_date, symbol, series),
    KEY idx_symbol (symbol, trade_date),
    KEY idx_date (trade_date)
) ENGINE=InnoDB;
"""


def ensure_schema(engine):
    with engine.begin() as conn:
        conn.execute(text(SCHEMA))


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Referer": "https://www.nseindia.com/"})
    try:
        s.get("https://www.nseindia.com", timeout=12)   # cookie warmup
    except requests.RequestException:
        pass
    return s


def _num(series):
    return pd.to_numeric(series.astype(str).str.strip().replace({"-": None, "": None}),
                         errors="coerce")


def _parse_csv(txt, d):
    """Parse one bhavcopy payload, or None if this is not actually a CSV.

    NSE answers an expired session with an HTML challenge page carrying HTTP
    200, so status alone is not proof of data. Validate the header before
    handing anything to the parser.
    """
    head = txt[:400].lstrip().upper()
    if "SYMBOL" not in head or "<HTML" in head:
        return None
    try:
        df = pd.read_csv(_io.StringIO(txt))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError):
        return None

    df.columns = [c.strip().upper() for c in df.columns]
    if "SYMBOL" not in df.columns or "SERIES" not in df.columns:
        return None

    df["SERIES"] = df["SERIES"].astype(str).str.strip()
    df = df[df["SERIES"] == "EQ"].copy()          # ordinary equity only
    if df.empty:
        return None

    out = pd.DataFrame({
        "trade_date": d,
        "symbol": df["SYMBOL"].astype(str).str.strip(),
        "series": df["SERIES"],
        "prev_close": _num(df["PREV_CLOSE"]),
        "open_price": _num(df["OPEN_PRICE"]),
        "high_price": _num(df["HIGH_PRICE"]),
        "low_price": _num(df["LOW_PRICE"]),
        "close_price": _num(df["CLOSE_PRICE"]),
        "volume": _num(df["TTL_TRD_QNTY"]),
        "turnover": _num(df["TURNOVER_LACS"]) if "TURNOVER_LACS" in df else None,
        "deliv_pct": _num(df["DELIV_PER"]) if "DELIV_PER" in df else None,
    })
    return out.where(pd.notnull(out), None)


def fetch_day(session, d, retry=True):
    """One trading day, or None. Weekends and holidays 404, which is normal.

    Returns (dataframe_or_None, session) so the caller picks up a refreshed
    session when the old one had to be replaced.
    """
    url = ("https://nsearchives.nseindia.com/products/content/"
           f"sec_bhavdata_full_{d:%d%m%Y}.csv")
    try:
        r = session.get(url, timeout=25)
    except requests.RequestException:
        return None, session

    if r.status_code == 404:
        return None, session                      # holiday or weekend

    if r.status_code == 200 and len(r.content) >= 500:
        df = _parse_csv(r.text, d)
        if df is not None:
            return df, session

    # 200 with junk, or a block: the session has gone stale. Rebuild it once.
    if retry:
        time.sleep(2.0)
        session = _session()
        return fetch_day(session, d, retry=False)
    return None, session


UPSERT = text("""
INSERT INTO nse_universe
    (trade_date, symbol, series, prev_close, open_price, high_price,
     low_price, close_price, volume, turnover, deliv_pct)
VALUES
    (:trade_date, :symbol, :series, :prev_close, :open_price, :high_price,
     :low_price, :close_price, :volume, :turnover, :deliv_pct)
ON DUPLICATE KEY UPDATE
    close_price=VALUES(close_price), volume=VALUES(volume),
    turnover=VALUES(turnover), deliv_pct=VALUES(deliv_pct);
""")


def _clean(value):
    """One cell, ready for the driver.

    NaN has to become None for every numeric column, not just volume.
    `df.where(pd.notnull(df), None)` looks like it does this but does not: on a
    float column pandas converts the None straight back to NaN, so the NaN
    survives into the record dicts and pymysql rejects it with
    "nan can not be used with MySQL". That is what broke the 14 Sep 2026 run —
    it had worked for weeks until a day arrived where a row's turnover or
    delivery percentage came through as "-" and parsed to NaN.
    """
    if value is None:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None            # NaN and +/-inf
    if value is pd.NaT:
        return None
    return value


def store(engine, df):
    if df is None or df.empty:
        return 0
    rows = []
    for r in df.to_dict(orient="records"):
        row = {k: _clean(v) for k, v in r.items()}
        v = row.get("volume")
        row["volume"] = int(v) if v is not None else None
        rows.append(row)
    with engine.begin() as conn:
        conn.execute(UPSERT, rows)
    return len(rows)


def existing_dates(engine, start, end):
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT DISTINCT trade_date FROM nse_universe "
            "WHERE trade_date BETWEEN :s AND :e"), {"s": start, "e": end}).fetchall()
    return {r[0] for r in rows}


def backfill(engine, start, end):
    ensure_schema(engine)
    done = existing_dates(engine, start, end)
    session = _session()

    d, total, days, skipped = start, 0, 0, 0
    consecutive_misses = 0
    while d <= end:
        if d.weekday() >= 5 or d in done:          # weekend or already stored
            d += timedelta(days=1)
            continue
        df, session = fetch_day(session, d)
        if df is not None:
            total += store(engine, df)
            days += 1
            if days % 25 == 0:
                print(f"   {d}  {days} days, {total:,} rows", flush=True)
            consecutive_misses = 0
        else:
            skipped += 1                            # holiday, or no file
            consecutive_misses += 1
            # A long unbroken run of misses means NSE is refusing us, not that
            # the market was shut for a month. Stop rather than burn the range.
            if consecutive_misses >= 25:
                print(f"[bhavcopy] Stopping at {d}: 25 consecutive failures "
                      f"— NSE is likely blocking. Re-run to resume.")
                break
        time.sleep(REQUEST_DELAY)
        d += timedelta(days=1)

    print(f"[bhavcopy] {days} trading days stored, {total:,} rows, "
          f"{skipped} dates with no file (holidays).")
    return 0


def gap_report(engine):
    """Quantify how much of the universe our registry never saw."""
    with engine.connect() as conn:
        span = conn.execute(text(
            "SELECT MIN(trade_date), MAX(trade_date), COUNT(DISTINCT trade_date) "
            "FROM nse_universe")).fetchone()
        if not span or span[0] is None:
            print("[gap] nse_universe is empty — run --backfill first.")
            return 2

        total_syms = conn.execute(text(
            "SELECT COUNT(DISTINCT symbol) FROM nse_universe")).scalar()
        registry = conn.execute(text(
            "SELECT COUNT(*) FROM ticker_registry")).scalar()

        # Symbols that traded but the registry never held.
        missing = conn.execute(text("""
            SELECT COUNT(DISTINCT u.symbol) FROM nse_universe u
             WHERE NOT EXISTS (SELECT 1 FROM ticker_registry r
                                WHERE r.ticker = CONCAT(u.symbol, '.NS'))
        """)).scalar()

        # Symbols that stopped trading before the latest date — delisted,
        # merged, or suspended. These are exactly what survivorship removes.
        dead = conn.execute(text("""
            SELECT COUNT(*) FROM (
                SELECT symbol, MAX(trade_date) last_seen
                  FROM nse_universe GROUP BY symbol
            ) t WHERE last_seen < (SELECT MAX(trade_date) FROM nse_universe)
                                   - INTERVAL 30 DAY
        """)).scalar()

        first_day = conn.execute(text(
            "SELECT COUNT(*) FROM nse_universe WHERE trade_date = :d"),
            {"d": span[0]}).scalar()
        last_day = conn.execute(text(
            "SELECT COUNT(*) FROM nse_universe WHERE trade_date = :d"),
            {"d": span[1]}).scalar()

    print()
    print("=" * 62)
    print(" SURVIVORSHIP GAP")
    print("=" * 62)
    print(f"  coverage            : {span[0]} to {span[1]}  ({span[2]} trading days)")
    print(f"  symbols on first day: {first_day:,}")
    print(f"  symbols on last day : {last_day:,}")
    print(f"  distinct symbols    : {total_syms:,}")
    print(f"  in ticker_registry  : {registry:,}")
    print(f"  never in registry   : {missing:,}")
    print(f"  stopped trading     : {dead:,}   <- removed by survivorship")
    print()
    print("  The training universe is today's index projected backwards. Every")
    print("  name above that stopped trading is one the model never had to")
    print("  price, and momentum is the factor that flatters most from it.")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="NSE bhavcopy point-in-time universe")
    ap.add_argument("--backfill", nargs=2, metavar=("START", "END"))
    ap.add_argument("--date", type=str)
    ap.add_argument("--gap", action="store_true")
    ap.add_argument("--backfill-recent", action="store_true",
                    help="last 10 days; for the nightly job")
    args = ap.parse_args()

    eng = get_engine()
    if args.backfill_recent:
        today = date.today()
        sys.exit(backfill(eng, today - timedelta(days=10), today))
    if args.backfill:
        s = datetime.strptime(args.backfill[0], "%Y-%m-%d").date()
        e = datetime.strptime(args.backfill[1], "%Y-%m-%d").date()
        sys.exit(backfill(eng, s, e))
    elif args.date:
        ensure_schema(eng)
        d = datetime.strptime(args.date, "%Y-%m-%d").date()
        _df, _ = fetch_day(_session(), d)
        n = store(eng, _df)
        print(f"[bhavcopy] {d}: {n} rows")
        sys.exit(0 if n else 1)
    elif args.gap:
        sys.exit(gap_report(eng))
    else:
        ap.print_help()
