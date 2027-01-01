"""
Decide whether a scheduled start should do the nightly run, or exit.

Why not simply start at the right time
--------------------------------------
Next-day ranges need the run to start after the close has settled (16:00 IST)
and to finish before the next one (15:30 IST). GitHub does not start scheduled
jobs on time: in December 2026 a 03:00 UTC schedule started anywhere from 09:06
to 22:35. Runs starting between about 10:00 and 16:00 UTC nearly always had
that day's prices for every stock; runs starting after 17:40 UTC had none of
them, because Yahoo blanks the newest close for some hours around midnight IST.

So the workflow has several start times, and each one asks this first. The
first to land after the close does the work. If that run came back without the
day's prices, one more may try, normally the next morning.

    py -3.13 run_due.py      # prints run=true or run=false, for GITHUB_OUTPUT
"""
import sys
from datetime import datetime, time, timedelta, timezone

from sqlalchemy import text

from db import get_engine

IST = timezone(timedelta(hours=5, minutes=30))
SETTLED = time(16, 0)          # same margin as ingest.SETTLE_HOUR_IST
TOO_LATE = time(12, 45)        # a run takes up to ~2h15 and must beat 15:30
MAX_TRIES = 2                  # holidays never produce a bar; do not loop on them


def session_to_process(now):
    """The finished session a run starting now could still forecast from.

    None when it is too close to the next close to finish in time. Holidays are
    unknown here; MAX_TRIES bounds what one costs.
    """
    now = now.astimezone(IST)
    day = now.date()
    if day.weekday() < 5:
        if now.time() >= SETTLED:
            return day
        if now.time() >= TOO_LATE:
            return None
    day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def decide(now, newest_forecast, finishes):
    """(should_run, reason). `finishes` are UTC end times of complete runs."""
    session = session_to_process(now)
    if session is None:
        return False, "today's session has not finished; a later start will take it"
    if newest_forecast and newest_forecast >= session:
        return False, f"ranges from the {session} close already exist"
    settled = datetime.combine(session, SETTLED, IST)
    tries = sum(f.replace(tzinfo=timezone.utc) >= settled for f in finishes)
    if tries >= MAX_TRIES:
        return False, f"{tries} complete runs since {session}, still no bar: a holiday"
    return True, f"no ranges yet from the {session} close"


def main():
    import next_day
    engine = get_engine()
    next_day.ensure_schema(engine)
    with engine.connect() as c:
        newest = c.execute(text("SELECT MAX(as_of) FROM next_day_forecasts")).scalar()
        finishes = [r[0] for r in c.execute(text(
            "SELECT finished_at FROM pipeline_runs WHERE stage = 'digest' AND status = 'ok' "
            "ORDER BY id DESC LIMIT 10")) if r[0]]
    run, why = decide(datetime.now(timezone.utc), newest, finishes)
    print(f"run={'true' if run else 'false'}")
    print(why, file=sys.stderr)


if __name__ == "__main__":
    main()
