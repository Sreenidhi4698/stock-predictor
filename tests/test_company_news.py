"""News for every stock, results dates, world links, and correcting a grade.

Made-up data throughout: no network, no real database.
"""
import os
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["MARKET_DB_URL"] = "sqlite:///:memory:"

import numpy as np
import pandas as pd
import sqlalchemy as sa

import company_events as ce
import news_feeds as nf
import next_day as nd
import prediction_log as plog
import world_links as wl

ok = True


def check(label, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {label}{(' — ' + str(extra)) if extra else ''}")


print("=== is this headline about this company ===")
FIRST = Counter({"tata": 13, "container": 1, "bata": 1, "shipping": 1, "motilal": 1, "one": 1})


def about(ticker, name, title):
    return nf.mentions(title, nf.aliases(ticker, name, FIRST))


check("legal name is shortened", about("TATAPOWER.NS", "Tata Power Co. Ltd.", "Tata Power wins order - Mint"))
check("a sister company is not it", not about("TATAPOWER.NS", "Tata Power Co. Ltd.", "Tata Steel cuts output - Mint"))
check("the symbol counts", about("PAYTM.NS", "One 97 Communications Ltd.", "Paytm shares slip - Mint"))
check("a short symbol counts only in capitals",
      about("SCI.NS", "Shipping Corporation of India Ltd.", "SCI posts profit - Mint")
      and not about("SCI.NS", "Shipping Corporation of India Ltd.", "Top ten sci fi films - Mint"))
check("an ordinary word is not a company",
      not about("CONCOR.NS", "Container Corporation of India Ltd.", "Container ship runs aground - Mint"))
check("the publisher's name does not count",
      not about("BATAINDIA.NS", "Bata India Ltd.", "Markets close higher - Bata Times"))
check("pages that report nothing are dropped",
      all(nf.NOISE.search(t) for t in ("Bata Share Price Today - Upstox", "BATA Option Chain - Upstox"))
      and not nf.NOISE.search("Bata India shares hit 52-week low on weak sales - Mint"))

now = datetime.now().replace(microsecond=0)
feed = [{"title": t, "url": "u", "publisher": "Mint", "published_at": now - timedelta(days=d)}
        for t, d in (("Bata India opens stores - Mint", 1), ("Bata India opens stores - Reuters", 1),
                     ("Bata India old story - Mint", 40), ("Nike opens stores - Mint", 1))]
nf.fetch_rss = lambda *a, **k: feed
got = nf.fetch_company("BATAINDIA.NS", "Bata India Ltd.", FIRST)
check("one copy, recent, relevant", [a["title"] for a in got] == ["Bata India opens stores - Mint"])

print("\n=== a dead source is reported, and does not stop the night ===")


class StubEngine:
    """Enough of an engine for the stock list."""
    def connect(self): return self
    begin = connect
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, *a): return self
    def fetchall(self): return [(f"S{i}.NS", f"Stock{i} Ltd") for i in range(60)]


calls, recorded = [], []


def refuse(*a, **k):
    calls.append(1)
    raise nf.Refused("429")


nf.fetch_rss, nf.time.sleep = refuse, lambda s: None
nf.ce.ensure_schema = lambda e: None
nf.ce.record_check = lambda e, s, n, d="": recorded.append((s, n))
check("carries on with exit code 0", nf.ingest_companies(StubEngine()) == 0)
check("stops asking once refused repeatedly", len(calls) < 60, f"{len(calls)} requests for 60 stocks")
check("records that no stock was checked", recorded == [("company_news", 0)])

print("\n=== reading the exchange's answers ===")
m = ce.parse_meetings([
    {"bm_symbol": "A", "bm_date": "18-Jan-2027", "bm_purpose": "Financial Results",
     "bm_desc": "", "bm_timestamp": "08-Jan-2027 12:00:00"},
    {"bm_symbol": "B", "bm_date": "18-Jan-2027", "bm_purpose": "Fund Raising",
     "bm_desc": "To consider issue of shares", "bm_timestamp": "08-Jan-2027 12:00:00"},
    {"bm_symbol": "C", "bm_date": "-", "bm_purpose": "Financial Results", "bm_timestamp": None}])
check("only results meetings, and a broken row is skipped", [x["symbol"] for x in m] == ["A"])
check("an announcement says what happened, not that one was made",
      ce.describe({"attchmntText": "Bosch Limited has informed the Exchange about change in Director"})
      == "Change in Director"
      and ce.describe({"attchmntText": "X has informed the Exchange", "voiceSummary": "X won an order."})
      == "X won an order.")
check("company names match however they are written",
      ce.plain_name("The Ramco Cements Limited") == ce.plain_name("RAMCO CEMENTS LTD."))

print("\n=== the range knows about results, and only what was public ===")
days = pd.bdate_range("2027-01-04", periods=5)                 # Mon..Fri
d = pd.DataFrame([{"ticker": t, "date": x, "abs_60": .01} for t in ("A.NS", "B.NS") for x in days])


def flags(meeting, announced, ticker="A.NS"):
    f = nd.flag_results(d.copy(), pd.DataFrame([{
        "ticker": ticker, "meeting_date": date.fromisoformat(meeting),
        "announced_at": datetime.fromisoformat(announced)}]))
    f = f[f["ticker"] == "A.NS"].set_index("date")
    return ([x.day for x in f.index[f["res_next"] > 0]], [x.day for x in f.index[f["res_today"] > 0]])


check("flags the day before and the day itself", flags("2027-01-06", "2027-01-01 10:00") == ([5], [6]))
check("Saturday results belong to Friday", flags("2027-01-09", "2027-01-01 10:00") == ([8], []))
check("Monday results are seen on the last Friday", flags("2027-01-11", "2027-01-01 10:00") == ([8], []))
check("a later date is not flagged yet", flags("2027-01-13", "2027-01-01 10:00") == ([], []))
check("announced after the close: not known that day",
      flags("2027-01-06", "2027-01-05 18:00") == ([], [6]))
check("another company's results do not count", flags("2027-01-06", "2027-01-01 10:00", "B.NS") == ([], []))

rng = np.random.default_rng(3)
N, K = 900, 40
bd = pd.bdate_range("2023-01-02", periods=N)
frames, meetings = [], []
for s in range(K):
    r = rng.normal(0, .01, N)
    on = np.arange(20 + s % 40, N, 62)
    r[on[on + 1 < N] + 1] *= 4                                  # jumps the day after
    meetings += [{"ticker": f"S{s}.NS", "meeting_date": bd[i].date(),
                  "announced_at": bd[i] - pd.Timedelta(days=8)} for i in on]
    c = 100 * np.exp(np.cumsum(r))
    frames.append(pd.DataFrame({"ticker": f"S{s}.NS", "date": bd, "open": c, "close": c,
                                "high": c * 1.004, "low": c * .996}))
px, meetings = pd.concat(frames), pd.DataFrame(meetings)


def near(f):
    f = f[(f["res_today"] > 0) & f["actual"].notna()]
    return ((f["actual"] >= f["low"]) & (f["actual"] <= f["high"])).mean()


aware = nd.walk_forward(nd.build_features(px, meetings))
blind = nd.walk_forward(nd.build_features(px))
blind["res_today"] = aware["res_today"]
check("holds far more closes after results", near(aware) > near(blind) + .15,
      f"{near(aware):.2f} vs {near(blind):.2f}")
cut = bd[-40]
past = nd.walk_forward(nd.build_features(px[px["date"] <= cut], meetings))
a = past[past["date"] == cut].set_index("ticker")[["low", "high"]]
b = aware[aware["date"] == cut].set_index("ticker")[["low", "high"]]
check("same range when the future is removed", len(a) == K and np.allclose(a, b.loc[a.index]))

print("\n=== world links: finds the real ones, not the lucky ones ===")
W = 260
weeks = pd.date_range("2022-01-07", periods=W, freq="W-FRI")
factors = pd.DataFrame({k: rng.normal(0, .03, W) for k in ("oil", "gold", "nasdaq")}, index=weeks)
mkt = rng.normal(0, .02, W)
ret = pd.DataFrame({f"S{i}": mkt + rng.normal(0, .03, W) for i in range(200)}, index=weeks)
ret["S0"] -= .6 * factors["oil"]
ret["S1"] += .6 * factors["oil"]
ret["S2"] += np.where(np.arange(W) < W // 2, 1.1, -.2) * factors["gold"]   # reversed since
for i in range(10, 20):
    ret[f"S{i}"] += .25 * factors["nasdaq"]
industry = pd.Series({f"S{i}": "IT" if 10 <= i < 20 else f"G{i % 12}" for i in range(200)})
links = wl.find_links(ret, factors, industry)
check("a stock oil hurts and one it helps",
      links.get(("S0", "oil"), {}).get("b", 0) < -.3 and links.get(("S1", "oil"), {}).get("b", 0) > .3)
check("a link that reversed is dropped", ("S2", "gold") not in links)
check("a weak link shared by an industry is found",
      sum((f"S{i}", "nasdaq") in links for i in range(10, 20)) >= 8)
real = {("S0", "oil"), ("S1", "oil")} | {(f"S{i}", "nasdaq") for i in range(10, 20)}
check("few false ones among 600 pairs", len(set(links) - real) <= 3, sorted(set(links) - real))

print("\n=== correcting a grade ===")
eng = sa.create_engine("sqlite://", poolclass=sa.pool.StaticPool)
with eng.begin() as c:
    c.execute(sa.text("CREATE TABLE prediction_log (id INTEGER PRIMARY KEY, ticker TEXT, made_on TEXT,"
                      " horizon_days INT, predicted_return REAL, price_at_prediction REAL, resolved_on TEXT,"
                      " realized_return REAL, price_at_resolution REAL, direction_correct INT, abs_error REAL)"))
    c.execute(sa.text("CREATE TABLE daily_stock_data (ticker TEXT, date TEXT, close REAL)"))
    c.execute(sa.text("INSERT INTO daily_stock_data VALUES ('A','2027-01-04',50),('A','2027-01-05',51)"))
    c.execute(sa.text("INSERT INTO prediction_log VALUES "
                      "(1,'A','2027-01-04',1,.01,100,'2027-01-05',-.49,51,0,.5),"
                      "(2,'A','2027-01-04',1,.01,100,'2027-01-05',.02,51,1,.01)"))
try:
    plog.regrade(eng, [1, 2], "t")
    refused = False
except ValueError:
    refused = True
check("refuses to touch a grade that is right", refused and len(plog.misgraded(eng)) == 1)
plog.regrade(eng, [1], "split")
with eng.connect() as c:
    new = c.execute(sa.text("SELECT realized_return, direction_correct, price_at_prediction, "
                            "predicted_return FROM prediction_log WHERE id = 1")).fetchone()
    old = c.execute(sa.text("SELECT old_realized_return, new_realized_return "
                            "FROM prediction_log_corrections")).fetchall()
check("corrects the grade, not the prediction",
      abs(new[0] - .02) < 1e-9 and new[1] == 1 and new[2] == 100 and new[3] == .01)
check("keeps the old grade", len(old) == 1 and old[0][0] == -.49)

print("\n=== a backup feed does not count as a full check ===")
checked = []
ce.ensure_schema = lambda e: None
ce._universe = lambda e: ({"A.NS"}, {})
ce._insert = ce.store_meetings = lambda *a, **k: 0
ce.record_check = lambda e, source, n, d="": checked.append(source)
with eng.begin() as c:
    c.execute(sa.text("CREATE TABLE company_filings (filed_at TEXT)"))
ce.fetch_filings = lambda *a: ([], "rss")
ce.fetch_meetings = lambda *a: ([], "rss")
ce.update(eng)
check("results dates from RSS leave the last full check alone", "results_dates" not in checked, checked)
ce.fetch_meetings = lambda *a: ([], "api")
ce.update(eng)
check("the full list counts", "results_dates" in checked)

print("\nCOMPANY NEWS TESTS PASSED" if ok else "\nCOMPANY NEWS TESTS FAILED")
sys.exit(0 if ok else 1)
