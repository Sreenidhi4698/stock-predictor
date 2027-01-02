"""
Pipeline runner: executes the nightly stages, checks every exit code, and
records what happened.

Why this exists
---------------
The old update_market.bat ignored exit codes, so stage 2 ran happily after
stage 1 died. Worse, every script prints emoji, and Windows Python encodes
piped stdout as cp1252 — so under Task Scheduler (or any redirect) ingest.py
raised UnicodeEncodeError on its first print and the whole job failed silently.
It worked by hand and died when scheduled, which is exactly what happened
between 1 Aug and 31 Aug 2026.

Two fixes, both here rather than scattered across five scripts:
  * child processes run with PYTHONUTF8=1, so emoji never crash a redirect
  * every stage's exit code is checked, recorded, and stops the run

Usage
-----
    py -3.13 run_pipeline.py                # full nightly run
    py -3.13 run_pipeline.py --only ingest  # one stage
    py -3.13 run_pipeline.py --skip train   # everything but train
    py -3.13 run_pipeline.py --history      # recent runs
"""

import argparse
import os
import subprocess
import sys
import uuid
from datetime import datetime

from sqlalchemy import create_engine, text

# The runner's own stdout is subject to the very bug it exists to fix: under a
# redirect, Windows Python encodes it as cp1252 and any non-ASCII byte raises.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from db import get_engine, database_url  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "logs")

# (name, argv, description). Order matters:
#   verify sits after features so a NULL-close day from Yahoo halts the run
#     loudly instead of silently ranking on stale bars;
#   resolve must run after ingest brings in fresh prices, but before train
#     replaces the model that made the calls.
STAGES = [
    ("ingest",    ["ingest.py"],                       "Fetch prices and macro"),
    ("repair",    ["ingest.py", "--repair"],            "Re-fetch tickers missing the latest bar"),
    # The news stages report a dead source and carry on: a night without news is
    # not worth losing the night's prices and ranges over. watchdog.py notices.
    ("news",      ["news_feeds.py", "--companies"],     "Company news for every stock"),
    ("events",    ["company_events.py", "--update"],    "NSE announcements and results dates"),
    ("features",  ["features.py"],                     "Recompute indicators and targets"),
    ("verify",    ["verify_data.py"],                  "Assert the latest bar actually landed"),
    ("universe",  ["bhavcopy.py", "--backfill-recent"], "Point-in-time NSE universe"),
    ("fundament", ["fundamentals.py", "--stale", "7"], "Refresh fundamentals older than a week"),
    ("newsfeeds", ["news_feeds.py", "--all", "--limit", "15"], "Sector and world news"),
    ("links",     ["world_links.py", "--update"],      "Measure which world events move which stocks"),
    ("resolve",   ["prediction_log.py", "--resolve"],  "Score matured predictions"),
    ("train",     ["train.py"],                        "Retrain, predict, log calls"),
    # Calibration turns a decile into "what names like this historically
    # returned", which is the only number the UI shows beside a rank. It was
    # never a pipeline stage, so the table was populated once by hand and
    # then silently went stale -- and arrived empty on the new database,
    # leaving every row in the UI showing a dash.
    ("calibrate", ["signals.py", "--calibrate"],       "Decile -> historical return mapping"),
    ("rank",      ["signals.py", "--rank"],            "Score and rank the universe"),
    ("thesis",    ["thesis.py", "--top", "50"],         "Build and store theses for the shortlist"),
    ("scorecard", ["prediction_log.py", "--scorecard"], "Print live track record"),
    ("nextday",   ["next_day.py", "--run"],            "Grade yesterday's ranges, issue tomorrow's"),
    ("morning",   ["overnight.py", "--score"],         "Grade this morning's updates"),
    ("exits",     ["exits.py", "--check"],              "Review holdings against the exit policy"),
    ("digest",    ["digest.py"],                        "Assemble the daily Today digest"),
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id           BIGINT AUTO_INCREMENT PRIMARY KEY,
    run_id       CHAR(12)     NOT NULL,
    stage        VARCHAR(32)  NOT NULL,
    started_at   DATETIME     NOT NULL,
    finished_at  DATETIME     NULL,
    duration_s   INT          NULL,
    exit_code    INT          NULL,
    status       VARCHAR(12)  NOT NULL,
    error_tail   TEXT         NULL,
    KEY idx_run (run_id),
    KEY idx_started (started_at)
) ENGINE=InnoDB;
"""





def ensure_schema(engine):
    with engine.begin() as conn:
        conn.execute(text(SCHEMA))


def _record(engine, run_id, stage, started, finished, code, status, tail):
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO pipeline_runs
                (run_id, stage, started_at, finished_at, duration_s,
                 exit_code, status, error_tail)
            VALUES (:run_id, :stage, :started, :finished, :dur,
                    :code, :status, :tail)
        """), {
            "run_id": run_id, "stage": stage, "started": started,
            "finished": finished,
            "dur": int((finished - started).total_seconds()) if finished else None,
            "code": code, "status": status,
            "tail": (tail or "")[-4000:] or None,
        })


def run_stage(engine, run_id, name, argv, log_file):
    started = datetime.now()
    print(f"\n[{name}] started {started:%H:%M:%S}", flush=True)

    # PYTHONUTF8=1 is the fix for the emoji/cp1252 crash: it forces UTF-8 for
    # the child's stdout regardless of whether it is a console or a pipe.
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")

    # Stream rather than buffer: ingest runs for half an hour, and a log that
    # only appears once the stage ends is useless while you are waiting on it.
    lines = []
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*70}\n[{name}] started {started:%Y-%m-%d %H:%M:%S}\n{'='*70}\n")
        f.flush()
        try:
            proc = subprocess.Popen(
                [sys.executable, "-u", *argv],
                cwd=HERE, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", bufsize=1,
            )
            for line in proc.stdout:
                f.write(line)
                f.flush()
                lines.append(line)
                if len(lines) > 400:            # keep memory flat on long runs
                    del lines[:200]
            code = proc.wait()
        except Exception as e:                              # launch failure
            code = -1
            lines.append(f"{type(e).__name__}: {e}\n")
            f.write(lines[-1])

        finished = datetime.now()
        dur = (finished - started).total_seconds()
        f.write(f"\n[{name}] exit={code} ({dur:.0f}s)\n")

    status = "ok" if code == 0 else "failed"
    out = "".join(lines)
    tail = out.strip()
    _record(engine, run_id, name, started, finished, code, status, tail)

    if code == 0:
        print(f"[{name}] ok ({dur:.0f}s)", flush=True)
    else:
        print(f"[{name}] FAILED exit={code} ({dur:.0f}s)", flush=True)
        for line in (tail or "").strip().splitlines()[-12:]:
            print(f"    | {line}", flush=True)

    return code == 0, out


def show_history(engine, limit=20):
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT run_id, MIN(started_at) started,
                   SUM(status='failed') failures, COUNT(*) stages,
                   SUM(duration_s) total_s
              FROM pipeline_runs
             GROUP BY run_id ORDER BY started DESC LIMIT :lim
        """), {"lim": limit}).mappings().fetchall()
    if not rows:
        print("No runs recorded yet.")
        return
    print(f"\n{'RUN':<14}{'STARTED':<21}{'STAGES':>7}{'FAILED':>8}{'TIME':>8}")
    print("-" * 58)
    for r in rows:
        mark = "  <-- FAILED" if r["failures"] else ""
        print(f"{r['run_id']:<14}{str(r['started']):<21}{r['stages']:>7}"
              f"{r['failures']:>8}{(r['total_s'] or 0):>7}s{mark}")
    print()


def main():
    p = argparse.ArgumentParser(description="Nightly pipeline runner")
    p.add_argument("--only", nargs="+", help="run only these stages")
    p.add_argument("--skip", nargs="+", default=[], help="skip these stages")
    p.add_argument("--keep-going", action="store_true",
                   help="continue after a stage fails (default: stop)")
    p.add_argument("--history", action="store_true", help="show recent runs")
    args = p.parse_args()

    engine = get_engine()
    ensure_schema(engine)

    if args.history:
        show_history(engine)
        return 0

    os.makedirs(LOG_DIR, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    log_file = os.path.join(LOG_DIR, f"{datetime.now():%Y%m%d_%H%M%S}_{run_id}.log")

    stages = [s for s in STAGES if s[0] not in args.skip]
    if args.only:
        stages = [s for s in stages if s[0] in args.only]
    if not stages:
        print("No stages selected.")
        return 2

    t0 = datetime.now()
    print("=" * 62)
    print(f" PIPELINE RUN {run_id}   {t0:%Y-%m-%d %H:%M:%S}")
    print(f" stages: {', '.join(s[0] for s in stages)}")
    print(f" log:    {log_file}")
    print("=" * 62)

    failed = []
    for name, argv, _desc in stages:
        ok, _ = run_stage(engine, run_id, name, argv, log_file)
        if not ok:
            failed.append(name)
            if not args.keep_going:
                print(f"\nStopping: '{name}' failed. "
                      f"Later stages would run on stale or partial data.")
                break

    total = (datetime.now() - t0).total_seconds()
    print("\n" + "=" * 62)
    if failed:
        print(f" RUN {run_id} FAILED after {total:.0f}s — stages: {', '.join(failed)}")
        print(f" Full output: {log_file}")
    else:
        print(f" RUN {run_id} OK — {len(stages)} stages in {total:.0f}s")
    print("=" * 62)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
