"""Apply schema.sql to the database MARKET_DB_URL points at.

Every statement is CREATE TABLE IF NOT EXISTS, so this is safe to re-run and
safe against a database that already holds data.

TiDB speaks the MySQL wire protocol but is not byte-for-byte MariaDB, so a few
clauses in a MariaDB dump have to be adjusted rather than replayed verbatim.
Each adjustment below is narrow and is listed in the output, so nothing is
changed quietly.

    py -3.13 init_schema.py              # apply
    py -3.13 init_schema.py --dry-run    # show what would run
"""
import argparse
import re
import sys
from pathlib import Path

from sqlalchemy import text

from db import get_engine, safe_url

HERE = Path(__file__).resolve().parent
SCHEMA = HERE / "schema.sql"

# (pattern, replacement, why) -- applied to each statement before it is run.
ADJUSTMENTS = [
    (r"\bCREATE TABLE\s+(?!IF NOT EXISTS)", "CREATE TABLE IF NOT EXISTS ",
     "make every create idempotent"),
    (r"\s+ROW_FORMAT=\w+", "", "ROW_FORMAT is a storage-engine detail MariaDB "
                               "emits and TiDB ignores"),
    (r"\bAUTO_INCREMENT=\d+\s*", "", "a dump's next-id counter should not carry "
                                     "over to an empty table"),
    # MariaDB 11.4 writes utf8mb4_uca1400_ai_ci, which TiDB does not have.
    # Asked the target server directly (SHOW COLLATION WHERE Charset='utf8mb4')
    # and it offers utf8mb4_0900_ai_ci -- also accent- and case-insensitive,
    # just UCA 9.0.0 rather than 14.0.0. Mapping to utf8mb4_bin instead would
    # have silently made every string comparison case-sensitive.
    (r"utf8mb4_uca1400_ai_ci", "utf8mb4_0900_ai_ci",
     "MariaDB-only collation; TiDB's nearest equivalent is utf8mb4_0900_ai_ci"),
    (r"\bCHARACTER SET utf8mb3\b", "CHARACTER SET utf8mb4",
     "utf8mb3 is deprecated"),
]


def statements(sql_text):
    """Split on semicolons at end of line, ignoring comment lines."""
    cleaned = "\n".join(l for l in sql_text.splitlines()
                        if not l.strip().startswith("--"))
    return [s.strip() for s in cleaned.split(";\n") if s.strip()]


def adjust(stmt):
    applied = []
    for pattern, repl, why in ADJUSTMENTS:
        new = re.sub(pattern, repl, stmt, flags=re.IGNORECASE)
        if new != stmt:
            applied.append(why)
            stmt = new
    return stmt, applied


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(SCHEMA))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"{path.name} not found.\n\n"
              "  Capture it from the old database first:\n"
              "      py -3.13 dump_schema.py")
        sys.exit(1)

    stmts = statements(path.read_text(encoding="utf-8"))
    print(f"{len(stmts)} statements from {path.name}")
    print(f"Target: {safe_url()}\n")

    engine = get_engine()
    with engine.connect() as conn:
        before = {r[0] for r in conn.execute(text("SHOW TABLES"))}

    created, skipped = [], []

    # One connection for the whole run, with foreign key checks off.
    # The dump is in alphabetical order, not dependency order, so
    # daily_stock_data arrives before the ticker_registry it references. The
    # alternative is a topological sort of the FK graph; switching the check
    # off for the duration is what a schema load normally does, and the
    # constraints are still created and enforced afterwards.
    with engine.connect() as conn:
        if not args.dry_run:
            conn.execute(text("SET SESSION foreign_key_checks = 0"))

        for stmt in stmts:
            stmt, applied = adjust(stmt)
            name = re.search(r"CREATE TABLE IF NOT EXISTS\s+`?(\w+)`?", stmt, re.I)
            name = name.group(1) if name else "?"
            if name in before:
                skipped.append(name)
                continue
            if args.dry_run:
                print(f"  would create {name}"
                      + (f"  [{'; '.join(applied)}]" if applied else ""))
                continue
            try:
                conn.execute(text(stmt))
                conn.commit()
                created.append(name)
                print(f"  created {name}"
                      + (f"  [{'; '.join(applied)}]" if applied else ""))
            except Exception as e:
                print(f"  FAILED {name}: {str(e)[:300]}")
                sys.exit(1)

        if not args.dry_run:
            conn.execute(text("SET SESSION foreign_key_checks = 1"))

    if skipped:
        print(f"\n  already present, left alone: {', '.join(sorted(skipped))}")
    if not args.dry_run:
        with engine.connect() as conn:
            after = sorted(r[0] for r in conn.execute(text("SHOW TABLES")))
        print(f"\n  {len(created)} created. Database now has {len(after)} tables:")
        print(f"  {', '.join(after)}")
