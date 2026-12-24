"""The public API must not let a URL reach the SQL parser.

/api/asset/data/{ticker} takes its ticker from the URL path. It used to build
SQL by f-string, so against the deployed API `RELIANCE.NS' OR '1'='1` returned
rows and a bare apostrophe returned a 500 carrying the query back out. The API
is public and the database credential is the cluster's root user.

These payloads are read-only on purpose: proving the parameters are bound does
not require trying to destroy anything.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HERE = Path(__file__).resolve().parent
DB = HERE / "sqli_test.db"
if DB.exists():
    DB.unlink()
os.environ["MARKET_DB_URL"] = "sqlite:///" + DB.as_posix()
os.environ.pop("WRITE_KEY", None)

import sqlalchemy as sa
from sqlalchemy import text

eng = sa.create_engine(os.environ["MARKET_DB_URL"])
with eng.begin() as c:
    c.execute(text("CREATE TABLE daily_stock_data (date DATE, ticker TEXT, close REAL,"
                   " sma_50 REAL, bb_upper REAL, bb_lower REAL, rsi_14 REAL,"
                   " macd REAL, macd_signal REAL, macd_hist REAL)"))
    c.execute(text("CREATE TABLE stock_news (ticker TEXT, date DATETIME, title TEXT,"
                   " publisher TEXT, url TEXT, article_sentiment REAL)"))
    c.execute(text("CREATE TABLE latest_predictions (ticker TEXT, prediction_date DATE,"
                   " predicted_return_7d REAL, predicted_return_30d REAL,"
                   " justification TEXT, shap_values TEXT)"))
    c.execute(text("CREATE TABLE model_performance (ticker TEXT, win_rate_7d REAL,"
                   " mae_7d REAL, win_rate_30d REAL, mae_30d REAL)"))
    for i in range(5):
        c.execute(text("INSERT INTO daily_stock_data VALUES (:d,'REAL.NS',10,10,11,9,50,0,0,0)"),
                  {"d": f"2026-12-{10+i}"})
    c.execute(text("INSERT INTO daily_stock_data VALUES ('2026-12-10','SECRET.NS',99,99,99,99,99,0,0,0)"))

import main  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(main.app)
ok = True


def check(label, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {label}{('  ' + extra) if extra else ''}")


def bars(resp):
    try:
        return len(resp.json().get("chart_data", []))
    except Exception:
        return None


print("=== control ===")
r = client.get("/api/asset/data/REAL.NS")
check("a normal ticker still works", r.status_code == 200 and bars(r) == 5, f"{bars(r)} bars")

print("\n=== injection payloads ===")
PAYLOADS = [
    ("always-true tail", "REAL.NS' OR '1'='1"),
    ("bare apostrophe", "REAL.NS'"),
    ("comment-out tail", "REAL.NS'--"),
    ("union select", "REAL.NS' UNION SELECT date,close,0,0,0,0,0,0,0 FROM daily_stock_data--"),
    ("other ticker via OR", "NOTHING' OR ticker='SECRET.NS"),
]
for label, payload in PAYLOADS:
    r = client.get("/api/asset/data/" + payload)
    n = bars(r)
    # Treated as a literal ticker, it simply matches nothing. What must never
    # happen is rows coming back, or a 500 leaking the statement.
    good = r.status_code == 200 and n == 0
    check(label, good, f"HTTP {r.status_code}, {n} bars")

print("\n=== the payload is stored/compared verbatim, not executed ===")
with eng.connect() as c:
    still = c.execute(text("SELECT COUNT(*) FROM daily_stock_data")).scalar()
check("no rows were added or removed", still == 6, f"{still} rows")
tables = {r[0] for r in eng.connect().execute(
    text("SELECT name FROM sqlite_master WHERE type='table'"))}
check("all tables intact", len(tables) == 4, str(sorted(tables)))

print("\nSQL INJECTION CLOSED" if ok else "\nSTILL INJECTABLE")
sys.exit(0 if ok else 1)
