"""
Append this week's live scorecard to track_record.csv.

Two jobs, both of which need a real commit:

1. A history of accuracy. The scorecard only ever shows the running total, so
   it cannot say whether the signal is improving or fading. One row per horizon
   per week can, and git dates each row, so the record cannot be quietly
   rewritten after the fact.

2. Keeping the schedule alive. GitHub disables scheduled workflows in a public
   repository after 60 days without activity. Nobody pushing for two months is
   the expected state of this project, and it would have stopped both the
   nightly job and the watchdog that is meant to notice.

Only aggregate prediction statistics are written. Nothing about holdings.

    py -3.13 track_record.py
"""
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import next_day
from db import get_engine
from prediction_log import scorecard

PATH = Path(__file__).resolve().parent / "track_record.csv"
RANGE_PATH = PATH.with_name("next_day_record.csv")
RANGE_METRICS = ["n", "days", "coverage", "half_width",
                 "naive_coverage", "naive_half_width", "worst_day"]
METRICS = ["n_resolved", "n_dates", "rank_ic", "rank_ic_stability",
           "decile_spread", "hit_rate", "mae", "mean_predicted", "mean_realized"]
FIELDS = ["recorded_on", "horizon_days", *METRICS]


def _fmt(value):
    if value is None:
        return ""
    return f"{value:.6f}" if isinstance(value, float) else str(value)


def _write(path, fields, new, today):
    """Add rows to a CSV, replacing any already recorded for today."""
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["recorded_on"] != today]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows + new)
    return new


def _today():
    return datetime.now(timezone.utc).date().isoformat()


def append(card, path=PATH, today=None):
    """One row per horizon."""
    today = today or _today()
    return _write(path, FIELDS, [
        {"recorded_on": today, "horizon_days": str(h),
         **{m: _fmt(s.get(m)) for m in METRICS}}
        for h, s in sorted(card["horizons"].items())], today)


def append_ranges(card, path=RANGE_PATH, today=None):
    """One row for the next-day ranges, once any have been graded."""
    if card["status"] != "ok":
        return []
    today = today or _today()
    return _write(path, ["recorded_on", *RANGE_METRICS], [
        {"recorded_on": today, **{m: _fmt(card.get(m)) for m in RANGE_METRICS}}], today)


if __name__ == "__main__":
    engine = get_engine()
    card = scorecard(engine)
    if card["status"] != "ok":
        # Fail rather than write nothing: no commit means no activity.
        print(f"No scorecard to record: {card.get('message')}")
        sys.exit(1)
    next_day.ensure_schema(engine)
    for row in append(card) + append_ranges(next_day.scorecard(engine)):
        print(row)
