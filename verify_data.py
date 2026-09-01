"""
Post-ingest data verification.

The point
---------
Yahoo does not always return a usable bar. Around the US session boundary the
previous NSE day comes back with real volume but a NULL close (observed
2026-09-01 02:05 IST, while the same bar was populated at 22:00 IST the evening
before). `ingest.py` drops rows with a null close, which is the right call — but
it drops them silently, so a run can "succeed" having written nothing new.

That is a guessing game about scheduling. This turns it into a fact: after
ingest, assert that the latest expected bar actually landed for most of the
universe, and fail loudly if it did not. The nightly run then either says the
data is good or tells you it isn't.

Exit codes: 0 = healthy, 1 = failed a threshold, 2 = could not check.

CLI
---
    py -3.13 verify_data.py
    py -3.13 verify_data.py --max-staleness 4 --min-coverage 0.80
"""

import argparse
import os
import sys
from datetime import date, timedelta

from sqlalchemy import create_engine, text

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

DB_URL = os.environ.get(
    "MARKET_DB_URL", "mysql+pymysql://root:admin@localhost:3306/market_data"
)


def get_engine():
    return create_engine(DB_URL)


def business_days_between(a, b):
    """Weekday count between two dates. NSE holidays make this an upper bound
    on how stale the data really is, which is the safe direction to err."""
    days, cur = 0, a
    while cur < b:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            days += 1
    return days


def verify(engine, max_staleness=4, min_coverage=0.80, as_of=None):
    as_of = as_of or date.today()
    problems, notes = [], []

    with engine.connect() as c:
        latest = c.execute(text("SELECT MAX(date) FROM daily_stock_data")).scalar()
        if latest is None:
            print("[verify] daily_stock_data is empty.")
            return 2

        active = c.execute(text(
            "SELECT COUNT(*) FROM ticker_registry WHERE is_active = 1")).scalar()
        with_bar = c.execute(text(
            "SELECT COUNT(DISTINCT ticker) FROM daily_stock_data WHERE date = :d"),
            {"d": latest}).scalar()
        with_close = c.execute(text(
            "SELECT COUNT(DISTINCT ticker) FROM daily_stock_data "
            "WHERE date = :d AND close IS NOT NULL"), {"d": latest}).scalar()
        # Features must have run, or the API serves NaN and the ranking is stale.
        with_feat = c.execute(text(
            "SELECT COUNT(DISTINCT ticker) FROM daily_stock_data "
            "WHERE date = :d AND sma_50 IS NOT NULL"), {"d": latest}).scalar()
        nifty = c.execute(text("SELECT MAX(date) FROM macro_data")).scalar()

    staleness = business_days_between(latest, as_of)
    coverage = (with_close / active) if active else 0.0
    feat_cov = (with_feat / with_close) if with_close else 0.0

    print()
    print("=" * 58)
    print(" DATA VERIFICATION")
    print("=" * 58)
    print(f"  latest bar          : {latest}  ({staleness} business days old)")
    print(f"  macro latest        : {nifty}")
    print(f"  active tickers      : {active}")
    print(f"  with a bar          : {with_bar}")
    print(f"  with a close        : {with_close}  ({coverage*100:.1f}% coverage)")
    print(f"  with features       : {with_feat}  ({feat_cov*100:.1f}% of closes)")

    if staleness > max_staleness:
        problems.append(
            f"data is {staleness} business days old (limit {max_staleness}) — "
            f"the nightly job has not landed a fresh bar")
    if coverage < min_coverage:
        problems.append(
            f"only {coverage*100:.1f}% of active tickers have a close on {latest} "
            f"(limit {min_coverage*100:.0f}%) — likely a NULL-close window at Yahoo")
    if with_bar and with_close < with_bar:
        notes.append(
            f"{with_bar - with_close} tickers have a bar but no close on {latest}; "
            f"those rows were dropped and will backfill on the next run")
    if with_close and feat_cov < 0.95:
        problems.append(
            f"only {feat_cov*100:.1f}% of the latest bars have indicators — "
            f"run the features stage, or the API will return NaN")

    print()
    for n in notes:
        print(f"  note: {n}")
    for p in problems:
        print(f"  FAIL: {p}")
    if not problems:
        print("  OK — data is fresh and complete enough to rank on.")
    print("=" * 58)
    return 1 if problems else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verify ingested market data")
    ap.add_argument("--max-staleness", type=int, default=4,
                    help="business days the latest bar may lag today")
    ap.add_argument("--min-coverage", type=float, default=0.80,
                    help="fraction of active tickers needing a close")
    args = ap.parse_args()
    sys.exit(verify(get_engine(), args.max_staleness, args.min_coverage))
