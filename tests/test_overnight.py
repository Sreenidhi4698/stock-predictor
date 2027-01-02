"""The morning update: it must not see the answer, and must explain itself.

Made-up data throughout: no network, no real database.
"""
import json
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["MARKET_DB_URL"] = "sqlite:///:memory:"

import numpy as np
import pandas as pd
import sqlalchemy as sa

import next_day as nd
import overnight as on

ok = True


def check(label, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {label}{(' — ' + str(extra)) if extra != '' else ''}")


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


print("=== when an update may be made ===")
FRI, TUE = date(2027, 1, 8), date(2027, 1, 5)
check("not before US markets close", not on.decide(utc(2027, 1, 5, 20, 0), TUE, None)[0])
check("yes, overnight", on.decide(utc(2027, 1, 5, 22, 0), TUE, None)[0])
check("yes, up to India's open", on.decide(utc(2027, 1, 6, 3, 44), TUE, None)[0])
check("never once India has opened", not on.decide(utc(2027, 1, 6, 3, 45), TUE, None)[0])
check("all weekend after a Friday", on.decide(utc(2027, 1, 9, 12, 0), FRI, None)[0]
      and on.decide(utc(2027, 1, 11, 3, 0), FRI, None)[0])
check("only once", not on.decide(utc(2027, 1, 5, 22, 0), TUE, TUE)[0])
check("nothing to update is not an error", not on.decide(utc(2027, 1, 5, 22, 0), None, None)[0])

print("\n=== only US closes from before India opened ===")
sessions = pd.to_datetime(["2027-01-04", "2027-01-05", "2027-01-06"])
us = pd.Series([100, 110, 121, 999.], index=pd.to_datetime(
    ["2027-01-03", "2027-01-04", "2027-01-05", "2027-01-06"]))
m = on.overnight_moves({"sp": us}, sessions, "2027-01-07")["sp"]
check("uses the US day just finished", abs(m.iloc[0] - np.log(1.1)) < 1e-9)
us2 = us.copy(); us2.iloc[2] = 5.0
m2 = on.overnight_moves({"sp": us2}, sessions, "2027-01-07")["sp"]
check("the next US day cannot change it", m.iloc[0] == m2.iloc[0] and m.iloc[1] != m2.iloc[1])

print("\n=== blank closes and US holidays ===")
DAY = int(pd.Timestamp("2027-01-05 14:30").timestamp())


def chart(close, last_at, last=50.0):
    return {"timestamp": [DAY - 86400, DAY], "indicators": {"quote": [{"close": [49.0, close]}]},
            "meta": {"gmtoffset": 0, "regularMarketTime": last_at, "regularMarketPrice": last}}


s = on.parse_chart(chart(None, DAY + 9000))
check("a blank newest close is filled from the last trade", s.iloc[-1] == 50.0)
s = on.parse_chart(chart(None, DAY - 86400))
try:
    on.check_ready({"sp": s}, pd.Timestamp("2027-01-05")); refused = False
except on.NotReady:
    refused = True
check("a blank that cannot be filled stops the update", refused)
flat = pd.Series([1.0], index=pd.to_datetime(["2026-12-31"]))
blank = pd.Series([1.0, np.nan], index=pd.to_datetime(["2026-12-31", "2027-01-01"]))
on.check_ready({"sp": flat, "inda": flat, "vix": blank}, pd.Timestamp("2027-01-01"))
check("a US holiday does not stop it, whatever Yahoo leaves blank", True)

print("\n=== a real overnight link is found, and only from the past ===")
rng = np.random.default_rng(3)
days = pd.bdate_range("2023-01-02", periods=900)
push = pd.Series(rng.normal(0, 0.01, 901), index=pd.bdate_range("2023-01-02", periods=901))
names = [f"S{i:02d}.NS" for i in range(40)]
# Each India day answers the US day before it, half as strongly.
mk = 0.5 * push.shift(1).reindex(days).fillna(0).to_numpy() + rng.normal(0, 0.003, 900)
world = {k: (100 * np.exp(push.cumsum())) if k == "sp" else
         pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 901))), index=push.index)
         for k in on.FACTORS}
px = []
for t in names:
    c = 100 * np.exp(np.cumsum(mk + rng.normal(0, 0.006, 900)))
    px.append(pd.DataFrame({"ticker": t, "date": days, "open": c, "high": c * 1.005,
                            "low": c * .995, "close": c}))
px = pd.concat(px)
x = nd.build_features(px)
ses = np.sort(x["date"].unique())
moves = on.overnight_moves(world, ses, nd.next_weekday(ses[-1]))
f, parts = on.forecast(x, moves)
d = on.direction(f["expected"], f["actual"])
check("direction beats a coin flip", d["all"]["right"] > 0.6, round(d["all"]["right"], 3))
check("clear leans are right more often", d["clear"]["right"] > d["none"]["right"])
done = f.dropna(subset=["actual"])
check("ranges still hold about 90%", 0.87 < ((done.actual >= done.low) & (done.actual <= done.high)).mean() < 0.93)

cut = ses[-30]
late = x["date"] >= cut
x2 = x.copy(); x2.loc[late, "next_ret"] *= -3
f2, _ = on.forecast(x2, moves)
a, b = (q[q["date"] <= cut].set_index(["ticker", "date"])[["expected", "low", "high"]] for q in (f, f2))
check("later outcomes cannot change an earlier forecast", np.allclose(a, b.loc[a.index]))

print("\n=== end to end, on a throwaway database ===")
eng = sa.create_engine("sqlite://", poolclass=sa.pool.StaticPool, connect_args={"check_same_thread": False})
AS_OF = pd.Timestamp(ses[-1]).date()
with eng.begin() as c:
    px.assign(date=px["date"].dt.strftime("%Y-%m-%d")).to_sql("daily_stock_data", c, index=False)
    c.execute(sa.text("CREATE TABLE next_day_forecasts (ticker TEXT, as_of DATE, base_close REAL,"
                      " low_return REAL, high_return REAL)"))
    c.execute(sa.text("CREATE TABLE ticker_registry (ticker TEXT, company_name TEXT)"))
    c.execute(sa.text("CREATE TABLE macro_news (topic TEXT, title TEXT, publisher TEXT, url TEXT, published_at TEXT)"))
    for t in names:
        c.execute(sa.text("INSERT INTO next_day_forecasts VALUES (:t,:a,100,-.03,.03)"),
                  {"t": t, "a": str(AS_OF)})
on.FAMILIAR = names[:2]
check("before the first morning, the home page still works",
      on.outlook(eng)["market"] is None and len(on.outlook(eng)["familiar"]) == 2)
on.ensure_schema(eng)
on.state = lambda e: (AS_OF, None)
on.fetch_world = lambda: world
nd.load_prices = lambda e, n: px
nd.load_results = lambda e, n: None
start, end, us_day, target = on.window(AS_OF)
n = on.run(eng, now=start)
check("one update per stock", n == len(names), n)
m = on.for_ticker(eng, names[0], AS_OF, 100.0)
total = sum(q["effect"] for q in m["drivers"]) + m["usual"]
check("the reasons add up to the forecast", abs(np.expm1(total) - m["expected_return"]) < 1e-9)
check("the best guess is inside its range", m["low"] < m["best"] < m["high"])
o = on.outlook(eng)
check("the home page shows it", o["market"] and o["familiar"][0]["best"] is not None)
json.dumps(o); json.dumps(m)
check("an unknown stock has no update", on.for_ticker(eng, "NO.NS", AS_OF, 1.0) is None)
with eng.begin() as c:
    for t in names:
        c.execute(sa.text("INSERT INTO daily_stock_data (ticker, date, close) VALUES (:t, :d, 1)"),
                  {"t": t, "d": str(target.date())})
with eng.begin() as c:       # make the next close a small, known move
    c.execute(sa.text("UPDATE daily_stock_data SET close = 1.01 * (SELECT p.close FROM daily_stock_data p "
                      "WHERE p.ticker = daily_stock_data.ticker AND p.date LIKE :a) WHERE date = :d"),
              {"a": f"{AS_OF}%", "d": str(target.date())})
with eng.begin() as c:
    for i, (title, who) in enumerate([
            ("Fed holds rates as Wall Street slips - Reuters", "Reuters"),
            ("Fed holds rates as Wall Street slips - Reuters", "Reuters"),
            ("This ETF could make you a millionaire - The Motley Fool", "The Motley Fool"),
            ("XYZ share price today live - Mint", "Mint")]):
        c.execute(sa.text("INSERT INTO macro_news VALUES (:g, :t, :w, :u, :p)"),
                  {"g": on.TOPICS["us"][0], "t": title, "w": who, "u": str(i),
                   "p": str(start - pd.Timedelta(hours=1))})
h = on.headlines(eng, "us", start - pd.Timedelta(hours=5), start)
check("only newsroom headlines are shown, once, without the publisher repeated",
      [x["title"] for x in h] == ["Fed holds rates as Wall Street slips"], h)
on.datetime = type("D", (datetime,), {"now": classmethod(lambda cls, tz=None: start.replace(tzinfo=tz))})
check("every update is graded once", on.score(eng) == len(names) and on.score(eng) == 0)
live = on.record(eng)["live"]
check("the live record is kept", live["n"] == len(names) and live["coverage"] == 1.0
      and live["direction"]["all"]["right"] in (0.0, 1.0), live["coverage"])

print("\nOVERNIGHT TESTS PASSED" if ok else "\nOVERNIGHT TESTS FAILED")
sys.exit(0 if ok else 1)
