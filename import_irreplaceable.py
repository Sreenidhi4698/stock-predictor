"""
Replay an irreplaceable-data export into a database.

Run this against the NEW database (TiDB, or anywhere else) AFTER the pipeline
has run once, so the schema comes from the code rather than from this script.

Every value goes in as a bound parameter. Nothing in the file is ever parsed as
SQL, so a thesis narrative full of apostrophes and backslashes cannot break the
import or inject anything.

Usage
-----
    py -3.13 import_irreplaceable.py export/irreplaceable_20261120_010746.json
    py -3.13 import_irreplaceable.py <file> --dry-run
"""

import argparse
import json
import sys
from datetime import datetime, timedelta
from decimal import Decimal

from sqlalchemy import inspect, text

from db import get_engine, safe_url

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

CHUNK = 200


def _decode(v):
    if isinstance(v, dict) and "__type__" in v:
        kind, raw = v["__type__"], v["v"]
        if kind == "datetime":
            return datetime.fromisoformat(raw)
        if kind == "date":
            return datetime.fromisoformat(raw).date()
        if kind == "timedelta":
            return timedelta(seconds=raw)
        if kind == "decimal":
            return Decimal(raw)
        if kind == "bytes":
            return bytes.fromhex(raw)
    return v


def _insert_sql(engine, table, cols):
    """An insert that skips rows already present, in the target's own dialect.

    Re-running this must be harmless: a half-finished restore should be fixable
    by just running it again. MySQL and TiDB spell that INSERT IGNORE, SQLite
    INSERT OR IGNORE, Postgres ON CONFLICT DO NOTHING. Being dialect-aware also
    means the round trip can be exercised against SQLite in a test rather than
    only against the real target.
    """
    name = engine.dialect.name
    quote = '"' if name in ("postgresql", "sqlite") else "`"
    collist = ", ".join(f"{quote}{c}{quote}" for c in cols)
    params = ", ".join(f":{c}" for c in cols)
    tbl = f"{quote}{table}{quote}"

    if name in ("mysql", "mariadb"):
        return f"INSERT IGNORE INTO {tbl} ({collist}) VALUES ({params})"
    if name == "sqlite":
        return f"INSERT OR IGNORE INTO {tbl} ({collist}) VALUES ({params})"
    if name == "postgresql":
        return (f"INSERT INTO {tbl} ({collist}) VALUES ({params}) "
                f"ON CONFLICT DO NOTHING")
    return f"INSERT INTO {tbl} ({collist}) VALUES ({params})"


def load(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("format_version") != 1:
        raise ValueError(f"Unexpected format_version: {doc.get('format_version')}")
    return doc


def restore(engine, doc, dry_run=False):
    existing = set(inspect(engine).get_table_names())
    total = 0

    for tbl, rows in doc.get("tables", {}).items():
        if not rows:
            print(f"  {tbl:<24} nothing to restore")
            continue
        if tbl not in existing:
            print(f"  {tbl:<24} TABLE MISSING — run the pipeline first so the "
                  f"schema exists")
            continue

        cols = list(rows[0].keys())
        # Only columns the target actually has, so an export from an older
        # schema still restores what it can instead of failing outright.
        target_cols = {c["name"] for c in inspect(engine).get_columns(tbl)}
        use = [c for c in cols if c in target_cols]
        dropped = [c for c in cols if c not in target_cols]

        stmt = text(_insert_sql(engine, tbl, use))

        payload = [{c: _decode(r.get(c)) for c in use} for r in rows]

        if dry_run:
            print(f"  {tbl:<24} would insert {len(payload):>6} rows"
                  + (f"  (ignoring {dropped})" if dropped else ""))
            continue

        written = 0
        with engine.begin() as conn:
            for i in range(0, len(payload), CHUNK):
                conn.execute(stmt, payload[i:i + CHUNK])
                written += len(payload[i:i + CHUNK])
        total += written
        print(f"  {tbl:<24} {written:>6} rows"
              + (f"  (ignored columns: {dropped})" if dropped else ""))

    return total


def verify(engine, doc):
    print("\n  verification")
    ok = True
    with engine.connect() as conn:
        for tbl, rows in doc.get("tables", {}).items():
            try:
                have = conn.execute(text(f"SELECT COUNT(*) FROM `{tbl}`")).scalar()
            except Exception:
                print(f"    {tbl:<24} cannot read")
                ok = False
                continue
            want = len(rows)
            # >= rather than ==: INSERT IGNORE is deliberately re-runnable, and
            # the target may legitimately hold rows this export never had.
            good = have >= want
            ok &= good
            print(f"    {tbl:<24} exported={want:<6} in target={have:<6} "
                  f"{'ok' if good else 'MISSING ROWS'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Replay an irreplaceable-data export")
    ap.add_argument("file")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--create-schema", action="store_true",
        help="Create the three target tables first. Needed when restoring "
             "into a fresh database, before the pipeline has ever run "
             "against it.")
    args = ap.parse_args()

    doc = load(args.file)
    print(f"Export from {doc.get('source')} at {doc.get('exported_at')}")
    if doc.get("summary"):
        s = doc["summary"]
        print(f"  prediction_log {s.get('oldest_call')} .. {s.get('newest_call')}, "
              f"{s.get('resolved')} already scored")
    print(f"\nRestoring into {safe_url()}\n")

    if args.create_schema and not args.dry_run:
        # A fresh database has no tables and this script only inserts. The
        # owning modules already hold their own DDL, so ask them
        # rather than keeping a second copy here that can drift.
        import portfolio
        import prediction_log
        import next_day
        import thesis
        for mod in (prediction_log, next_day, portfolio, thesis):
            mod.ensure_schema(get_engine())
        print("  Created the target tables.")

    n = restore(get_engine(), doc, args.dry_run)
    if not args.dry_run:
        good = verify(get_engine(), doc)
        print(f"\n  {n} rows restored.")
        sys.exit(0 if good else 1)
