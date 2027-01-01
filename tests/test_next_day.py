"""Next-day ranges, and the split handling they depend on.

Everything here runs on made-up prices, with no network and no database.
"""
import os
import sys
import types
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["MARKET_DB_URL"] = "sqlite:///:memory:"

import numpy as np
import pandas as pd

# ingest imports gnews at module level. It is a pipeline dependency that CI does
# not install for these tests, and nothing here fetches news.
sys.modules.setdefault("gnews", types.SimpleNamespace(GNews=None))

import ingest
import next_day as nd
import prediction_log as plog

ok = True


def check(label, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {label}{(' — ' + str(extra)) if extra else ''}")


print("=== ranges on simulated prices ===")
rng = np.random.default_rng(7)
N_DAYS, N_STOCKS = 950, 40
days = pd.bdate_range("2023-01-02", periods=N_DAYS)
# Volatility that clusters, so there is something to learn.
market = np.exp(np.convolve(rng.normal(0, .25, N_DAYS + 20), np.ones(20) / 4, "valid"))[:N_DAYS]
frames = []
for s in range(N_STOCKS):
    r = rng.standard_t(5, N_DAYS) * 0.01 * market
    close = 100 * np.exp(np.cumsum(r))
    wiggle = np.abs(rng.normal(0, .006, N_DAYS)) * market
    frames.append(pd.DataFrame({
        "ticker": f"S{s}.NS", "date": days, "open": np.r_[100, close[:-1]], "close": close,
        "high": np.maximum(close, np.r_[100, close[:-1]]) * (1 + wiggle),
        "low": np.minimum(close, np.r_[100, close[:-1]]) * (1 - wiggle)}))
px = pd.concat(frames)
full = nd.walk_forward(nd.build_features(px))
s = nd.summarise(full)
check("coverage lands near 90%", 0.87 <= s["coverage"] <= 0.93, f"{s['coverage']:.3f}")
check("narrower than the naive range", s["half_width"] < s["naive_half_width"],
      f"{s['half_width']:.4f} vs {s['naive_half_width']:.4f}")

cut = days[-40]
past = nd.walk_forward(nd.build_features(px[px["date"] <= cut]))
a = past[past["date"] == cut].set_index("ticker")[["low", "high"]]
b = full[full["date"] == cut].set_index("ticker")[["low", "high"]]
check("a range does not change when the future is removed",
      len(a) == N_STOCKS and np.allclose(a, b.loc[a.index]))
newest = full[full["date"] == days[-1]]
check("the newest session gets a range and has no outcome yet",
      len(newest) == N_STOCKS and newest["actual"].isna().all())

print("\n=== grading ===")
D = [date(2027, 1, 4) + timedelta(days=i) for i in range(5)]


def pend(as_of):
    return pd.DataFrame([{"ticker": "A.NS", "as_of": as_of, "low_return": -.03,
                          "high_return": .03, "naive_low": -.01, "naive_high": .01}])


def bars(closes):
    return pd.DataFrame({"ticker": "A.NS", "date": D[:len(closes)], "close": closes})


g = nd.grade(pend(D[0]), bars([100, 102]))
check("graded against the next close", g and abs(g[0]["actual"] - .02) < 1e-9
      and g[0]["inside"] == 1 and g[0]["naive"] == 0)
check("nothing to grade before the next close", nd.grade(pend(D[0]), bars([100])) == [])
check("a 50% jump waits for a restatement", nd.grade(pend(D[0]), bars([100, 50])) == [])
g = nd.grade(pend(D[0]), bars([50, 50.5]))
check("once restated, a split is not a miss", g and g[0]["inside"] == 1)
g = nd.grade(pend(D[0]), bars([100, 70, 71, 72]))
check("a real crash still counts as a miss", g and g[0]["inside"] == 0)

print("\n=== a range is never written after its answer is known ===")
t = lambda *a: datetime(*a, tzinfo=nd.IST)
thu = date(2026, 12, 31)
check("same evening: allowed", not nd.target_already_closed(thu, t(2026, 12, 31, 18, 0)))
check("next morning, mid-session: allowed", not nd.target_already_closed(thu, t(2027, 1, 1, 10, 30)))
check("next day after the close: refused", nd.target_already_closed(thu, t(2027, 1, 1, 15, 45)))
fri = date(2027, 1, 1)
check("over a weekend: allowed", not nd.target_already_closed(fri, t(2027, 1, 3, 12, 0)))
check("UTC clock is converted", nd.target_already_closed(
    thu, datetime(2027, 1, 1, 10, 15, tzinfo=__import__("datetime").timezone.utc)))

print("\n=== which scheduled start does the work ===")
import run_due
u = lambda *a: datetime(*a, tzinfo=__import__("datetime").timezone.utc)
D31, D30 = date(2026, 12, 31), date(2026, 12, 30)
due = lambda now, newest, fin=(): run_due.decide(now, newest, [datetime(*f) for f in fin])[0]
check("after the close: runs", due(u(2026, 12, 31, 11, 0), D30))
check("already done today: skips", not due(u(2026, 12, 31, 13, 47), D31))
check("just before the close: skips", not due(u(2026, 12, 31, 9, 10), D30))
check("next morning, prices were missing last night: retries",
      due(u(2027, 1, 1, 3, 50), D30, [(2026, 12, 31, 19, 30)]))
check("holiday: gives up after two runs",
      not due(u(2027, 1, 1, 3, 50), D30, [(2026, 12, 31, 12, 30), (2026, 12, 31, 15, 0)]))
check("Monday morning still covers Friday",
      due(u(2027, 1, 4, 3, 50), D31) and run_due.session_to_process(u(2027, 1, 4, 3, 50)) == date(2027, 1, 1))

print("\n=== splits ===")
f = pd.DataFrame({"date": [d.isoformat() for d in D[:4]], "close": [50., 51, 52, 53]})
check("restated history is noticed",
      ingest.history_was_restated({D[0]: 100., D[1]: 102., D[2]: 104.}, f))
check("a corrected recent bar is not a restatement",
      not ingest.history_was_restated({D[0]: 50., D[1]: 51., D[2]: 55.}, f))
check("matching history is left alone",
      not ingest.history_was_restated({D[0]: 50., D[1]: 51.}, f))

h = pd.DataFrame({"date": [d.isoformat() for d in D[:4]], "volume": 1,
                  **{c: [300., 303, 202, 204] for c in ingest.PRICE_COLS}})
fixed = ingest.repair_partial_adjustment(h, "T.NS", lookup=lambda t, d: 0.0)
check("a jump NSE never saw is removed",
      np.allclose(fixed["close"], [200, 202, 202, 204]), fixed["close"].round(1).tolist())
same = ingest.repair_partial_adjustment(h, "T.NS", lookup=lambda t, d: -1 / 3)
check("a crash NSE confirms is kept", np.allclose(same["close"], h["close"]))
none = ingest.repair_partial_adjustment(h, "T.NS", lookup=lambda t, d: None)
check("with no NSE data nothing is changed", np.allclose(none["close"], h["close"]))

import sqlalchemy as sa
eng = sa.create_engine("sqlite://")
with eng.begin() as c:
    c.execute(sa.text("CREATE TABLE daily_stock_data (ticker TEXT, date TEXT, open REAL, "
                      "high REAL, low REAL, close REAL)"))
    for i, d in enumerate(D):
        c.execute(sa.text("INSERT INTO daily_stock_data VALUES ('A.NS',:d,:p,:p,:p,:p)"),
                  {"d": d.isoformat(), "p": 100.0 + i})
    c.execute(sa.text("INSERT INTO daily_stock_data VALUES ('B.NS',:d,9,9,9,9)"), {"d": D[0].isoformat()})
    ingest.rescale_older_rows(c, "A.NS", pd.DataFrame({"date": [D[2].isoformat()], "close": [51.0]}))
    got = c.execute(sa.text("SELECT ticker, close FROM daily_stock_data ORDER BY ticker, date")).fetchall()
check("rows older than the window move to the new scale, others do not",
      [round(r[1], 6) for r in got] == [50, 50.5, 102, 103, 104, 9], [r[1] for r in got])

print("\n=== older predictions survive a split ===")
pending = pd.DataFrame([{"id": 1, "ticker": "A.NS", "made_on": D[0], "horizon_days": 2,
                         "predicted_return": .01, "price_at_prediction": 100.0}])
real_read, stored = pd.read_sql, []


class FakeEngine:
    def begin(self): return self
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, stmt, rows): stored.extend(rows)


plog.pd.read_sql = lambda q, e, **k: (
    pending.copy() if "prediction_log" in str(q) else bars([50., 50.5, 51.]))
try:
    plog.resolve_pending(FakeEngine())
finally:
    plog.pd.read_sql = real_read
check("scored +2%, not -49%", stored and abs(stored[0]["realized_return"] - .02) < 1e-9,
      stored[0]["realized_return"] if stored else "nothing stored")

print("\nNEXT-DAY TESTS PASSED" if ok else "\nNEXT-DAY TESTS FAILED")
sys.exit(0 if ok else 1)
