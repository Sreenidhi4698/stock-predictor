"""
Export the data that cannot be rebuilt, ahead of moving to the cloud.

What is and is not worth saving
-------------------------------
Almost everything in this database is derived from free public sources and the
cloud pipeline will rebuild it on its first run: five years of prices, the NSE
bhavcopy universe, fundamentals, news, rankings, calibration.

Three tables cannot be rebuilt:

  prediction_log          Every call the system has served, written BEFORE the
                          outcome existed. That ordering is the entire point —
                          regenerate it from history and it becomes a backtest,
                          which is exactly the in-sample flattery this project
                          was built to escape.

  portfolio_transactions  What you actually bought and sold. Nothing else
                          knows this.

  thesis                  The reasoning captured at the moment of each call,
                          with its falsifiers. Rebuildable in form but not as a
                          point-in-time record, and it is what the exit engine
                          tests against.

Why JSON and not a .sql file
----------------------------
The first version of this wrote INSERT statements. Hand-rolling SQL string
literals means hand-rolling escaping, and that is dialect-specific: MySQL reads
\\' as an escaped quote, SQLite does not and wants '' instead, and MySQL itself
changes behaviour under NO_BACKSLASH_ESCAPES. The thesis narratives are
model-generated prose containing apostrophes, backslashes and newlines, so this
is precisely where that breaks — it did, in testing.

JSON has one unambiguous escaping standard, and import_irreplaceable.py replays
it with bound parameters, so no value is ever parsed as SQL.

Usage
-----
    py -3.13 export_irreplaceable.py
    py -3.13 export_irreplaceable.py --out C:\\somewhere\\else
"""

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from decimal import Decimal

from sqlalchemy import inspect, text

from db import get_engine, safe_url

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

TABLES = ["prediction_log", "prediction_log_corrections", "next_day_forecasts",
          "morning_market", "morning_forecasts", "portfolio_transactions", "thesis"]
FORMAT_VERSION = 1


def _encode(v):
    """One cell, as something JSON can hold without losing its type."""
    if isinstance(v, datetime):
        return {"__type__": "datetime", "v": v.isoformat(sep=" ")}
    if isinstance(v, date):
        return {"__type__": "date", "v": v.isoformat()}
    if isinstance(v, timedelta):
        return {"__type__": "timedelta", "v": v.total_seconds()}
    if isinstance(v, Decimal):
        # str, not float: these are money columns and float would round them.
        return {"__type__": "decimal", "v": str(v)}
    if isinstance(v, (bytes, bytearray)):
        return {"__type__": "bytes", "v": v.hex()}
    if isinstance(v, float) and v != v:          # NaN
        return None
    return v


def export(engine, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"irreplaceable_{stamp}.json")

    existing = set(inspect(engine).get_table_names())
    tables, counts = {}, {}

    with engine.connect() as conn:
        for tbl in TABLES:
            if tbl not in existing:
                print(f"  {tbl:<24} missing — skipped")
                counts[tbl] = None
                continue
            rows = [dict(r) for r in
                    conn.execute(text(f"SELECT * FROM `{tbl}`")).mappings()]
            tables[tbl] = [{k: _encode(v) for k, v in r.items()} for r in rows]
            counts[tbl] = len(rows)
            print(f"  {tbl:<24} {len(rows):>6} rows")

        summary = {}
        if counts.get("prediction_log"):
            summary = {
                "oldest_call": str(conn.execute(text(
                    "SELECT MIN(made_on) FROM prediction_log")).scalar()),
                "newest_call": str(conn.execute(text(
                    "SELECT MAX(made_on) FROM prediction_log")).scalar()),
                "resolved": conn.execute(text(
                    "SELECT COUNT(*) FROM prediction_log "
                    "WHERE resolved_on IS NOT NULL")).scalar(),
            }

    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "format_version": FORMAT_VERSION,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "source": safe_url(),
            "counts": counts,
            "summary": summary,
            "tables": tables,
        }, f, indent=1, ensure_ascii=False)

    print()
    print(f"  {path}  ({os.path.getsize(path)/1024:.0f} KB)")
    if summary:
        print()
        print(f"  prediction_log spans {summary['oldest_call']} to "
              f"{summary['newest_call']}; {summary['resolved']} already scored.")
        print("  Those made_on dates are the thing that cannot be recreated.")
    print()
    print("  Restore with:  py -3.13 import_irreplaceable.py <this file>")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export data the cloud cannot rebuild")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "export"))
    args = ap.parse_args()

    print(f"Exporting from {safe_url()}\n")
    try:
        export(get_engine(), args.out)
    except Exception as e:
        print(f"\nFailed: {e}")
        print("\nIs the database running? It was in a Docker container:")
        print("    docker ps -a            # find it")
        print("    docker start <name>     # bring it up")
        sys.exit(1)
