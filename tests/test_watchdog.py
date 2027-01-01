"""Does the watchdog actually fire?

A health check that cannot fail is worse than none: it manufactures
confidence. Each scenario below is a way this project has broken, or could.
The watchdog must report the healthy one clean and fail every other.
"""
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["MARKET_DB_URL"] = "sqlite:///:memory:"

import sqlalchemy as sa
from sqlalchemy import text

import watchdog

TODAY = date.today()


def weekdays_ago(n):
    d, left = TODAY, n
    while left > 0:
        d -= timedelta(days=1)
        if d.weekday() < 5:
            left -= 1
    return d


ALL_STAGES = ["ingest", "repair", "features", "verify", "universe", "fundament",
              "newsfeeds", "resolve", "train", "calibrate", "rank", "thesis",
              "scorecard", "exits", "digest"]


def build(bar_date, stages, statuses=None, total_secs=5000,
          newest_call=None, calls=1000, newest_range=TODAY, running=None,
          news=None):
    """A throwaway database in a particular state of health."""
    eng = sa.create_engine("sqlite://")
    statuses = statuses or ["ok"] * len(stages)
    with eng.begin() as c:
        c.execute(text("CREATE TABLE daily_stock_data (date DATE, ticker TEXT)"))
        c.execute(text("CREATE TABLE pipeline_runs (id INTEGER PRIMARY KEY, run_id TEXT,"
                       " stage TEXT, started_at DATETIME, finished_at DATETIME,"
                       " duration_s REAL, status TEXT)"))
        c.execute(text("CREATE TABLE prediction_log (id INTEGER PRIMARY KEY,"
                       " made_on DATE, resolved_on DATE)"))
        c.execute(text("CREATE TABLE next_day_forecasts (as_of DATE)"))
        if newest_range:
            c.execute(text("INSERT INTO next_day_forecasts VALUES (:d)"),
                      {"d": newest_range.isoformat()})
        c.execute(text("CREATE TABLE ticker_registry (ticker TEXT, is_active INT)"))
        for i in range(10):
            c.execute(text("INSERT INTO ticker_registry VALUES (:t, 1)"), {"t": f"S{i}"})
        if news is not None:
            c.execute(text("CREATE TABLE source_checks (source TEXT, checked_at DATETIME,"
                           " found INT, detail TEXT)"))
            for source, (day, found) in news.items():
                c.execute(text("INSERT INTO source_checks VALUES (:s,:d,:f,'')"),
                          {"s": source, "d": f"{day} 12:00:00", "f": found})
        # A second, newer run that has recorded only its first stages.
        for st in running or []:
            c.execute(text("INSERT INTO pipeline_runs (run_id, stage, started_at,"
                           " duration_s, status) VALUES ('r2',:s,:t,60,'ok')"),
                      {"s": st, "t": str(datetime.now() - timedelta(minutes=50))[:19]})
        if bar_date:
            c.execute(text("INSERT INTO daily_stock_data VALUES (:d,'X.NS')"),
                      {"d": bar_date.isoformat()})
        per = total_secs / max(len(stages), 1)
        for i, (st, status) in enumerate(zip(stages, statuses)):
            c.execute(text("INSERT INTO pipeline_runs (run_id, stage, started_at,"
                           " duration_s, status) VALUES ('r1',:s,:t,:d,:st)"),
                      {"s": st, "t": f"{TODAY - timedelta(days=1)} 09:00:00", "d": per, "st": status})
        if newest_call:
            for i in range(calls):
                c.execute(text("INSERT INTO prediction_log (made_on, resolved_on)"
                               " VALUES (:m, :r)"),
                          {"m": newest_call.isoformat(),
                           "r": newest_call.isoformat() if i % 2 else None})
    return eng


def run(label, eng, expect_fail):
    rep = watchdog.Report(quiet=True)
    try:
        watchdog.check(eng, rep)
    except Exception as e:
        rep.problems.append(str(e))
    failed = bool(rep.problems)
    good = failed == expect_fail
    verdict = "fires" if failed else "stays quiet"
    want = "should fire" if expect_fail else "should stay quiet"
    print(f"  {'PASS' if good else 'FAIL'}  {label:<44} {verdict:<12} ({want})")
    if failed and good and expect_fail:
        print(f"           -> {rep.problems[0][:96]}")
    return good


ok = True
print("=== scenarios ===")

ok &= run("everything working",
          build(weekdays_ago(0), ALL_STAGES, newest_call=TODAY), False)

ok &= run("long weekend (3 weekdays behind)",
          build(weekdays_ago(3), ALL_STAGES, newest_call=TODAY), False)

ok &= run("data stale: pipeline stopped a week ago",
          build(weekdays_ago(7), ALL_STAGES, newest_call=weekdays_ago(7)), True)

ok &= run("the 14 Dec case: killed by job timeout",
          build(weekdays_ago(0), ["ingest", "repair"], total_secs=172 * 60,
                newest_call=TODAY), True)

ok &= run("a stage failed outright",
          build(weekdays_ago(0), ALL_STAGES,
                statuses=["ok"] * 14 + ["failed"], newest_call=TODAY), True)

ok &= run("predictions stopped being logged",
          build(weekdays_ago(0), ALL_STAGES, newest_call=TODAY - timedelta(days=9)), True)

ok &= run("checked while tonight's run is going",
          build(weekdays_ago(0), ALL_STAGES, newest_call=TODAY,
                running=["ingest", "repair"]), False)

ok &= run("the run before the current one was killed",
          build(weekdays_ago(0), ["ingest"], newest_call=TODAY,
                running=["ingest", "repair"]), True)

ok &= run("next-day ranges quietly stopped",
          build(weekdays_ago(0), ALL_STAGES, newest_call=TODAY,
                newest_range=weekdays_ago(6)), True)

ok &= run("database empty / wiped",
          build(None, ALL_STAGES, newest_call=TODAY), True)

ok &= run("no runs ever recorded",
          build(weekdays_ago(0), [], newest_call=TODAY), True)

NEWS_OK = {s: (TODAY, 10) for s, _, _ in watchdog.NEWS_SOURCES}
ok &= run("every news source answering",
          build(weekdays_ago(0), ALL_STAGES, newest_call=TODAY, news=NEWS_OK), False)

ok &= run("results dates stopped arriving",
          build(weekdays_ago(0), ALL_STAGES, newest_call=TODAY,
                news={**NEWS_OK, "results_dates": (weekdays_ago(6), 10)}), True)

ok &= run("company news stopped arriving",
          build(weekdays_ago(0), ALL_STAGES, newest_call=TODAY,
                news={**NEWS_OK, "company_news": (weekdays_ago(6), 10)}), True)

rep = watchdog.Report(quiet=True)
watchdog.check(build(weekdays_ago(0), ALL_STAGES, newest_call=TODAY,
                     news={**NEWS_OK, "company_news": (TODAY, 3)}), rep)
partial = any("only 3 of 10" in n for n in rep.notes) and not rep.problems
print(f"  {'PASS' if partial else 'FAIL'}  news for only some stocks warns without failing")
ok &= partial

print("\n=== the timeout warning (does not fail, but must be said) ===")
rep = watchdog.Report(quiet=True)
watchdog.check(build(weekdays_ago(0), ALL_STAGES, total_secs=150 * 60,
                     newest_call=TODAY), rep)
warned = any("timeout" in n for n in rep.notes)
print(f"  {'PASS' if warned and not rep.problems else 'FAIL'}  "
      f"150 min run warns without failing   notes={len(rep.notes)} problems={len(rep.problems)}")
ok &= warned and not rep.problems

print("\nWATCHDOG CATCHES EVERY SCENARIO" if ok else "\nWATCHDOG MISSED SOMETHING")
sys.exit(0 if ok else 1)
