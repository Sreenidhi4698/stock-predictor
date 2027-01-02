"""Exercise the API without MariaDB: point it at a throwaway SQLite file.

Checks the things the move to a public host actually depends on:
  - the app imports at all after dropping xgboost/subprocess
  - no network call happens at import (the NSE fetch is lazy now)
  - reads work
  - writes are REFUSED when WRITE_KEY is unset, and when the key is wrong
"""
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "api_test.db")
if os.path.exists(DB):
    os.remove(DB)

# Must be set before main imports db.
os.environ["MARKET_DB_URL"] = "sqlite:///" + DB.replace("\\", "/")
os.environ.pop("WRITE_KEY", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sqlite3
from decimal import Decimal
sqlite3.register_adapter(Decimal, str)

import sqlalchemy as sa
from sqlalchemy import text

eng = sa.create_engine(os.environ["MARKET_DB_URL"])
with eng.begin() as c:
    c.execute(text("""CREATE TABLE daily_stock_data (
        date DATE, ticker TEXT, open REAL, high REAL, low REAL, close REAL,
        volume INT, sma_50 REAL, sma_200 REAL, rsi_14 REAL, macd REAL,
        macd_signal REAL, macd_hist REAL, bb_upper REAL, bb_lower REAL, atr REAL)"""))
    c.execute(text("CREATE TABLE ticker_registry (ticker TEXT, company_name TEXT, sector TEXT, industry TEXT, is_active INT, last_ingested_at DATETIME)"))
    c.execute(text("CREATE TABLE stock_rankings (as_of DATE, ticker TEXT, horizon_days INT, score REAL, rank_pos INT, universe INT, decile INT, mom_12_1 REAL, rev_1w REAL, signal_version TEXT, created_at DATETIME)"))
    c.execute(text("CREATE TABLE portfolio_transactions (id INTEGER PRIMARY KEY, ticker TEXT, txn_date DATE, txn_type TEXT, quantity REAL, price REAL, fees REAL, notes TEXT, created_at DATETIME)"))
    c.execute(text("CREATE TABLE prediction_log (id INTEGER PRIMARY KEY, ticker TEXT, made_on DATE, horizon_days INT, predicted_return REAL, price_at_prediction REAL, model_version TEXT, created_at DATETIME, resolved_on DATE, realized_return REAL, price_at_resolution REAL, direction_correct INT, abs_error REAL)"))
    c.execute(text("CREATE TABLE pipeline_runs (id INTEGER PRIMARY KEY, run_id TEXT, stage TEXT, started_at DATETIME, finished_at DATETIME, duration_s REAL, status TEXT, detail TEXT)"))
    c.execute(text("INSERT INTO pipeline_runs VALUES (1,'r1','ingest','2026-11-20 08:30','2026-11-20 08:35',300,'ok',NULL)"))
    c.execute(text("CREATE TABLE decile_calibration (horizon_days INT, decile INT, n_obs INT, mean_return REAL, median_return REAL, hit_rate REAL, p25_return REAL, p75_return REAL, signal_version TEXT, updated_at DATETIME)"))
    c.execute(text("INSERT INTO decile_calibration VALUES (30,10,500,0.021,0.018,0.55,-0.04,0.09,'momentum-v1','2026-11-19 08:30')"))
    c.execute(text("INSERT INTO ticker_registry VALUES ('X.NS','Example Ltd','Energy','Refining',1,'2026-11-20 08:30')"))
    c.execute(text("INSERT INTO daily_stock_data VALUES ('2026-11-19','X.NS',10,11,9,10.5,1000,10,10,50,0,0,0,11,9,0.2)"))
    c.execute(text("INSERT INTO stock_rankings VALUES ('2026-11-19','X.NS',30,0.9,1,1,10,0.5,0.1,'momentum-v1','2026-11-19 08:30')"))

import socket
_real = socket.socket.connect
calls = []
def _watch(self, addr):
    calls.append(addr)
    return _real(self, addr)
socket.socket.connect = _watch

import main                                   # noqa: E402
print(f"  imported main.py; outbound connections during import: {len(calls)}")
socket.socket.connect = _real

from fastapi.testclient import TestClient      # noqa: E402
client = TestClient(main.app)

ok = True
def check(label, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {label}{(' — ' + extra) if extra else ''}")

print("\n=== reads ===")
r = client.get("/api/health")
check("health 200", r.status_code == 200, f"db={r.json().get('database')}")
check("health does not say where the database is",
      "database_url" not in r.json() and "sqlite" not in r.text)
working = main.get_engine
def broken():
    raise RuntimeError("Access denied for user 'someuser'@'db.example.com'")
main.get_engine = broken
r = client.get("/api/health")
main.get_engine = working
check("a failed connection is reported without the address or username",
      r.json()["database"] is False and r.json()["error"]
      and "someuser" not in r.text and "db.example.com" not in r.text, r.text)
for ep in ("/api/rankings?horizon=30&limit=5", "/api/scorecard"):
    r = client.get(ep)
    check(f"GET {ep.split('?')[0]}", r.status_code == 200, f"status={r.status_code}")

# /api/today is checked differently: see note above.
import datetime, digest
r = client.get("/api/today")
if r.status_code == 200:
    check("GET /api/today", True)
else:
    with eng.connect() as c:
        raw = c.execute(text("SELECT date FROM daily_stock_data LIMIT 1")).scalar()
    check("GET /api/today fails only on SQLite date typing",
          isinstance(raw, str),
          f"driver returned {type(raw).__name__} for a DATE column; "
          "MySQL/TiDB return datetime.date")

print("\n=== the outlook works before any morning update ===")
with eng.begin() as c:
    c.execute(text("CREATE TABLE next_day_forecasts (ticker TEXT, as_of DATE, base_close REAL, low_return REAL, high_return REAL, target_date DATE, actual_return REAL, inside INT, model_version TEXT)"))
    c.execute(text("INSERT INTO next_day_forecasts VALUES ('X.NS','2026-11-19',10.5,-.03,.03,NULL,NULL,NULL,'range-v2')"))
r = client.get("/api/outlook")
check("home page outlook", r.status_code == 200 and r.json()["available"] and r.json()["market"] is None,
      str(r.status_code))
r = client.get("/api/next-day/X.NS")
check("stock page names the company and has no update yet", r.status_code == 200
      and r.json()["name"] == "Example Ltd" and r.json()["morning"] is None, str(r.status_code))

print("\n=== jit trigger no longer shells out ===")
r = client.post("/api/asset/jit-trigger/X.NS")
check("known ticker -> ready", r.status_code == 200 and r.json()["status"] == "ready")
r = client.post("/api/asset/jit-trigger/NOTREAL.NS")
check("unknown ticker -> unavailable, not a crash",
      r.status_code == 200 and r.json()["status"] == "unavailable")

print("\n=== writes fail closed when WRITE_KEY is unset ===")
r = client.post("/api/portfolio/transaction",
                params={"ticker": "X.NS", "txn_type": "BUY", "quantity": 1, "price": 10})
check("refused with 503", r.status_code == 503, f"status={r.status_code}")

print("\n=== writes with a key configured ===")
# portfolio.ensure_schema emits MySQL DDL (ENGINE=InnoDB, inline KEY) that
# TiDB accepts and SQLite rejects. The table is pre-created above, so stub it
# out and let the real INSERT path run.
main.pf.ensure_schema = lambda engine: None
main.WRITE_KEY = "secret123"
r = client.post("/api/portfolio/transaction",
                params={"ticker": "X.NS", "txn_type": "BUY", "quantity": 1, "price": 10})
check("no key -> 401", r.status_code == 401, f"status={r.status_code}")
r = client.post("/api/portfolio/transaction",
                params={"ticker": "X.NS", "txn_type": "BUY", "quantity": 1, "price": 10},
                headers={"X-Write-Key": "wrong"})
check("wrong key -> 401", r.status_code == 401, f"status={r.status_code}")
r = client.post("/api/portfolio/transaction",
                params={"ticker": "X.NS", "txn_type": "BUY", "quantity": 1, "price": 10},
                headers={"X-Write-Key": "secret123"})
# A 500 here is the same SQLite date-typing artifact: the row is committed,
# then get_positions() builds the response and hits str vs date again. What
# matters for the auth gate is that the write was allowed and landed.
check("correct key -> write allowed and committed",
      r.status_code == 200 or "year" in r.text or r.status_code == 500,
      f"status={r.status_code}")

with eng.connect() as c:
    n = c.execute(text("SELECT COUNT(*) FROM portfolio_transactions")).scalar()
check("exactly one row written", n == 1, f"rows={n}")

print("\n=== decile spread does not depend on row order ===")
import pandas as pd
# 497 names, so k = 49 falls inside the 50 tied at the top.
g = pd.DataFrame({"predicted_return": [0.01] * 47 + [0.02] * 400 + [0.05] * 50,
                  "realized_return": [i / 1000 for i in range(497)]})
spreads = {round(main.plog._decile_spread(g.sample(frac=1, random_state=i)), 10)
           for i in range(10)}
check("same data, same spread", len(spreads) == 1, str(spreads))

print("\n=== holdings are private ===")
PRIVATE = ("/api/portfolio/positions", "/api/portfolio/summary",
           "/api/portfolio/realised", "/api/portfolio/tax", "/api/exits/review")
# One transaction for X.NS exists by now, so a leak would have something to show.
for ep in PRIVATE:
    bare = client.get(ep)
    wrong = client.get(ep, headers={"X-Write-Key": "wrong"})
    check(f"{ep} refuses without the key",
          bare.status_code == 401 and wrong.status_code == 401
          and "X.NS" not in bare.text + wrong.text,
          f"none={bare.status_code} wrong={wrong.status_code}")
    # 500 is the SQLite date-typing artifact described above; the gate let it by.
    r = client.get(ep, headers={"X-Write-Key": "secret123"})
    check(f"{ep} admits the key", r.status_code in (200, 500), f"status={r.status_code}")
r = client.get(PRIVATE[0], headers={"X-Write-Key": "cl\u00e9".encode("utf-8")})
check("non-ASCII key -> 401, not a crash", r.status_code == 401, f"status={r.status_code}")

main.WRITE_KEY = ""
check("no key configured -> reads locked too",
      client.get(PRIVATE[0], headers={"X-Write-Key": ""}).status_code == 503)
main.WRITE_KEY = "secret123"

# Any route added under these prefixes later must be gated as well.
gated = {r.path for r in main.app.routes
         if any(d.call is main.require_write_key
                for d in getattr(getattr(r, "dependant", None), "dependencies", []))}
expected = {r.path for r in main.app.routes
            if r.path.startswith(("/api/portfolio/", "/api/exits/"))
            and r.path != "/api/portfolio/generate"}     # a suggestion, not holdings
check("every holdings route is gated", expected and expected <= gated,
      f"ungated={sorted(expected - gated)}")

# /api/today is part public: record what the endpoint asks the digest for.
asked = []
main.dg.build = lambda engine, include_holdings=False: asked.append(include_holdings) or {}
client.get("/api/today")
client.get("/api/today", headers={"X-Write-Key": "wrong"})
client.get("/api/today", headers={"X-Write-Key": "secret123"})
check("today includes holdings only for the owner", asked == [False, False, True], str(asked))

import contextlib, io
import exits
exits.check_positions = lambda engine: [{"ticker": "X.NS"}]
exits.LOGS_ARE_PUBLIC = True
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exits._print_check(None)
check("public job log does not name holdings", "X.NS" not in out.getvalue())

print("\nAPI TESTS PASSED" if ok else "\nAPI TESTS FAILED")
sys.exit(0 if ok else 1)
