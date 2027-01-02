"""Fail loudly when the pipeline stops working.

This project once went ten weeks without running because a desktop was
switched off and nothing said so. The machine is gone, but the failure mode is
not: on 14 Dec 2026 a run hit the 180-minute job timeout, got killed partway
through, and left behind only the stages that had already finished -- each one
marked 'ok'. By every record the system kept, nothing was wrong.

So this checks the things that indicate a working system from the outside,
rather than trusting a run to report its own death:

  - is the latest price bar recent?
  - did the last run actually reach its final stage?
  - did any stage in it fail?
  - are predictions still being written, and still being scored?
  - is the run time creeping toward the timeout that killed 14 Dec?

It exits non-zero when something is wrong, which is the whole point: GitHub
emails the repository owner when a scheduled workflow fails, so the alarm
needs no service, no account and no credential beyond the one already there.

    py -3.13 watchdog.py           # check, exit 1 if unhealthy
    py -3.13 watchdog.py --quiet   # only print problems
"""
import argparse
import os
import sys
from datetime import date, datetime, timedelta

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from db import get_engine

# A bar may legitimately be a few days old: weekends, and NSE holidays that
# this project does not track. Four weekdays is comfortably past a long
# weekend without being so loose that a dead pipeline goes unnoticed for a week.
MAX_WEEKDAYS_BEHIND = 4

# The nightly job's timeout. A run approaching it is the 14 Dec failure
# forming again, and is worth hearing about before it happens rather than after.
JOB_TIMEOUT_MIN = 180
RUN_WARN_FRACTION = 0.75

# The stage run_pipeline.py finishes with. A run that never recorded this
# stage did not complete, whatever its individual stages say.
FINAL_STAGE = "digest"

# Predictions should keep arriving. Nothing scored for this long means
# resolution has stalled even though runs appear to succeed.
MAX_DAYS_WITHOUT_NEW_PREDICTIONS = 5

# Next-day ranges are refused, without failing the run, when their answer is
# already public. That is right once and a fault if it keeps happening.
MAX_WEEKDAYS_WITHOUT_RANGES = 4

# A news source that stops answering looks like a quiet day from the inside: the
# stages report it and carry on. (source, label, does losing it matter enough to
# raise the alarm). Results dates do: ranges hold 89% of closes after results
# with them and 65% without.
NEWS_SOURCES = [("results_dates", "results dates", True),
                ("company_news", "company news", True),
                ("filings", "exchange announcements", False),
                ("world_links", "world event links", False)]
MAX_WEEKDAYS_WITHOUT_NEWS = 4
MIN_NEWS_COVERAGE = 0.8


def as_date(value):
    """Coerce whatever the driver returned into a date.

    PyMySQL hands back date objects; SQLite hands back strings; a DATETIME
    column gives a datetime. A health check that crashes on a driver
    difference is a health check nobody can trust, so normalise rather than
    assume.
    """
    if value is None or isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.fromisoformat(str(value)[:19]).date()


def still_running(started):
    """Could a run that started then still be going? Both clocks are UTC."""
    started = datetime.fromisoformat(str(started)[:19])
    return datetime.now() - started < timedelta(minutes=JOB_TIMEOUT_MIN)


def weekdays_between(start, end):
    """Weekdays from start to end, exclusive of start. Ignores holidays."""
    days = 0
    cur = start
    while cur < end:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            days += 1
    return days


class Report:
    def __init__(self, quiet=False):
        self.problems = []
        self.notes = []
        self.quiet = quiet

    def ok(self, label, detail=""):
        if not self.quiet:
            print(f"  OK    {label}{('  ' + detail) if detail else ''}")

    def warn(self, label, detail=""):
        self.notes.append(f"{label}: {detail}")
        print(f"  WARN  {label}{('  ' + detail) if detail else ''}")

    def fail(self, label, detail=""):
        self.problems.append(f"{label}: {detail}")
        print(f"  FAIL  {label}{('  ' + detail) if detail else ''}")


def check(engine, rep):
    today = date.today()

    with engine.connect() as c:
        latest_bar = as_date(c.execute(
            text("SELECT MAX(date) FROM daily_stock_data")).scalar())
        runs = c.execute(text("""
            SELECT run_id, MIN(started_at), MAX(finished_at),
                   SUM(duration_s), COUNT(*), SUM(status <> 'ok')
              FROM pipeline_runs
             GROUP BY run_id ORDER BY MIN(started_at) DESC LIMIT 2""")).fetchall()

        def stages_of(r):
            return [s[0] for s in c.execute(
                text("SELECT stage FROM pipeline_runs WHERE run_id = :r ORDER BY id"),
                {"r": r[0]})] if r else []

        run = runs[0] if runs else None
        stages = stages_of(run)
        if (len(runs) == 2 and FINAL_STAGE not in stages and not run[5]
                and still_running(run[1])):
            rep.ok("a run is in progress", f"started {run[1]}; judging the one before")
            run = runs[1]
            stages = stages_of(run)
        newest_range = as_date(c.execute(
            text("SELECT MAX(as_of) FROM next_day_forecasts")).scalar())
        n_active = c.execute(text(
            "SELECT COUNT(*) FROM ticker_registry WHERE is_active = 1")).scalar()
        try:
            sources = {s: (as_date(at), int(n)) for s, at, n in c.execute(
                text("SELECT source, checked_at, found FROM source_checks"))}
        except SQLAlchemyError:
            sources = {}
        try:
            newest_morning = as_date(c.execute(
                text("SELECT MAX(as_of) FROM morning_market")).scalar())
        except SQLAlchemyError:
            newest_morning = None
        newest_call, total_calls, scored = c.execute(text("""
            SELECT MAX(made_on), COUNT(*), SUM(resolved_on IS NOT NULL)
              FROM prediction_log""")).fetchone()
        newest_call = as_date(newest_call)

    # 1. Is the data current?
    if latest_bar is None:
        rep.fail("price data", "daily_stock_data is empty")
    else:
        behind = weekdays_between(latest_bar, today)
        detail = f"latest bar {latest_bar}, {behind} weekday(s) behind"
        if behind > MAX_WEEKDAYS_BEHIND:
            rep.fail("price data is stale", detail)
        else:
            rep.ok("price data is current", detail)

    # 2. Did the last run finish?
    if not run:
        rep.fail("pipeline runs", "nothing has ever been recorded")
        return
    run_id, started, finished, secs, n_stages, n_failed = run
    mins = (secs or 0) / 60

    if FINAL_STAGE not in stages:
        rep.fail(
            "last run did not complete",
            f"started {started}, recorded {n_stages} stage(s), never reached "
            f"'{FINAL_STAGE}'. A job killed by the {JOB_TIMEOUT_MIN}-minute "
            f"timeout looks exactly like this: the stages that finished are "
            f"all marked ok.")
    else:
        rep.ok("last run completed", f"{n_stages} stages, {mins:.0f} min, started {started}")

    # 3. Did anything in it fail?
    if n_failed:
        rep.fail("stages failed in the last run", f"{n_failed} of {n_stages}")
    else:
        rep.ok("no failed stages")

    # 4. Is it heading for the timeout?
    if mins > JOB_TIMEOUT_MIN * RUN_WARN_FRACTION:
        rep.warn(
            "run time approaching the timeout",
            f"{mins:.0f} min of a {JOB_TIMEOUT_MIN} min limit. 14 Dec 2026 was "
            f"killed this way and reported nothing.")

    # 5. Are predictions still being made?
    if newest_call is None:
        rep.fail("predictions", "none have ever been logged")
    else:
        age = (today - newest_call).days
        detail = f"newest {newest_call}, {total_calls:,} logged, {scored or 0:,} scored"
        if age > MAX_DAYS_WITHOUT_NEW_PREDICTIONS:
            rep.fail("predictions have stopped", detail)
        else:
            rep.ok("predictions are being logged", detail)


    # 6. And next-day ranges?
    if newest_range is None:
        rep.warn("next-day ranges", "none issued yet")
    else:
        behind = weekdays_between(newest_range, today)
        detail = f"newest from the {newest_range} close, {behind} weekday(s) behind"
        if behind > MAX_WEEKDAYS_WITHOUT_RANGES:
            rep.fail("next-day ranges have stopped", detail)
        else:
            rep.ok("next-day ranges are being issued", detail)

    # The morning update only sharpens those ranges, so losing it is a warning.
    if newest_morning is not None:
        behind = weekdays_between(newest_morning, today)
        detail = f"newest from the {newest_morning} close, {behind} weekday(s) behind"
        (rep.warn if behind > MAX_WEEKDAYS_WITHOUT_RANGES else rep.ok)("morning updates", detail)

    # 7. Are the news sources still answering?
    for source, label, serious in NEWS_SOURCES:
        if source not in sources:
            rep.warn(label, "never reached yet")
            continue
        at, found = sources[source]
        behind = weekdays_between(at, today)
        detail = f"last reached {at}, {found:,} found"
        if behind > MAX_WEEKDAYS_WITHOUT_NEWS:
            (rep.fail if serious else rep.warn)(f"{label} has stopped", detail)
        elif source == "company_news" and found < MIN_NEWS_COVERAGE * (n_active or 1):
            rep.warn(label, f"only {found} of {n_active} stocks checked on {at}")
        else:
            rep.ok(label, detail)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiet", action="store_true",
                    help="print only problems")
    args = ap.parse_args()

    print(f"Pipeline health check  {datetime.now():%Y-%m-%d %H:%M}\n")
    rep = Report(args.quiet)
    try:
        check(get_engine(), rep)
    except Exception as e:
        print(f"  FAIL  could not reach the database  {type(e).__name__}: {str(e)[:200]}")
        rep.problems.append(f"database unreachable: {e}")

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if rep.problems:
        body = ("### Pipeline is unhealthy\n\n"
                + "\n".join(f"- **{p}**" for p in rep.problems)
                + ("\n\n" + "\n".join(f"- _{n}_" for n in rep.notes) if rep.notes else ""))
        print(f"\n{len(rep.problems)} problem(s) found.")
    else:
        body = "### Pipeline is healthy\n\n" + (
            "\n".join(f"- _{n}_" for n in rep.notes) if rep.notes
            else "All checks passed.")
        print("\nHealthy." + (f" {len(rep.notes)} warning(s)." if rep.notes else ""))

    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(body + "\n")

    return 1 if rep.problems else 0


if __name__ == "__main__":
    sys.exit(main())
