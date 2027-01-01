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

from db import get_engine
from prediction_log import scorecard

PATH = Path(__file__).resolve().parent / "track_record.csv"
METRICS = ["n_resolved", "n_dates", "rank_ic", "rank_ic_stability",
           "decile_spread", "hit_rate", "mae", "mean_predicted", "mean_realized"]
FIELDS = ["recorded_on", "horizon_days", *METRICS]


def _fmt(value):
    if value is None:
        return ""
    return f"{value:.6f}" if isinstance(value, float) else str(value)


def append(card, path=PATH, today=None):
    """Write one row per horizon, replacing any already recorded for today."""
    today = today or datetime.now(timezone.utc).date().isoformat()
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["recorded_on"] != today]
    new = [{"recorded_on": today, "horizon_days": str(h),
            **{m: _fmt(s.get(m)) for m in METRICS}}
           for h, s in sorted(card["horizons"].items())]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows + new)
    return new


if __name__ == "__main__":
    card = scorecard(get_engine())
    if card["status"] != "ok":
        # Fail rather than write nothing: no commit means no activity.
        print(f"No scorecard to record: {card.get('message')}")
        sys.exit(1)
    for row in append(card):
        print(row)
