"""
The morning update: what the world did overnight, and what it means for today.

Why this exists
---------------
At India's close, nothing tested here could tell up from down for the next day.
But US markets trade while India sleeps, and by 9:15 the next morning their
close is known. That does carry information about India's next close.

What was measured (Jan 2027, each day predicted from earlier days only; run
--backtest for the current numbers, which are also in BACKTEST below)
  * overnight moves in US shares, in Indian shares traded in New York, in the
    US "fear gauge" and in oil call a single stock's direction right about 55%
    of the time, and about 64% on the nights that say something clearly
  * the 90% range can then be centred on that, which makes it a little narrower
  * the mood of a company's own headlines does NOT help: it matched the same
    day's move 2 times in 3 and the next day's 1 time in 2, over 3,440 cases.
    So news is shown as background and never moves the number

Nearly all of the effect is in the opening jump. This forecasts the close; it is
not a way to profit by buying after the market opens.

How
---
1. A regression on the last 500 sessions turns the overnight moves into an
   expected move for the typical stock.
2. Each stock gets that, scaled by how strongly it follows the market.
3. next_day.walk_forward() sets the 90% range around it.

The evening range in next_day.py is issued regardless and graded separately, so
the two can be compared, and a morning that never runs costs only the update.

CLI
---
    py -3.13 overnight.py --run        # grade, then issue if it is the right time
    py -3.13 overnight.py --due        # prints run=true or run=false
    py -3.13 overnight.py --score
    py -3.13 overnight.py --backtest
"""
import argparse
import json
import re
import sys
from datetime import datetime, time, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from sqlalchemy import bindparam, text
from sqlalchemy.exc import SQLAlchemyError

import news_feeds as nf
import next_day as nd
from db import get_engine

MODEL_VERSION = "morning-v1"

# key -> (Yahoo symbol, plain name, group it is explained under)
FACTORS = {
    "sp":   ("^GSPC", "US shares", "us"),
    "inda": ("INDA", "Indian shares traded in New York", "us"),
    "vix":  ("^VIX", "US fear gauge", "us"),
    "oil":  ("BZ=F", "Oil", "oil"),
}
TRAIN = 500               # sessions the market regression learns from
WARMUP = 150              # fewest it will work with
BETA_DAYS = 250
CLEAR = 0.004             # an expected move this big is a clear lean...
SLIGHT = 0.002            # ...and below this it is none: the usual daily drift alone
                          # can reach 0.1%, and that is not news
LOAD_DAYS = 1500

US_CLOSED = time(21, 10)        # UTC; 16:00 New York, in winter, plus a margin
INDIA_OPENS = time(3, 45)       # UTC; 09:15 IST

# From --backtest. "right" is how often the direction was right; always guessing
# "down" scored 0.519 over the same days, so that is the number to beat, not 0.5.
BACKTEST = {"measured_on": "2027-01-02", "days": 570, "coverage": 0.8999,
            "half_width": 0.0344, "evening_half_width": 0.0351, "worst_day": 0.2181,
            "direction": {"all": {"n": 270325, "right": 0.549},
                          "clear": {"n": 50761, "right": 0.628},
                          "slight": {"n": 59765, "right": 0.542},
                          "none": {"n": 159799, "right": 0.526}}}

# Shown on the home page: large, widely known companies.
FAMILIAR = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "SBIN.NS",
            "ITC.NS", "BHARTIARTL.NS", "MARUTI.NS"]

# Which stored world news belongs beside which driver.
TOPICS = {"us": ["global_markets", "us_fed", "us_tech"],
          "oil": ["crude_oil", "geopolitics"]}

SCHEMA = ["""
CREATE TABLE IF NOT EXISTS morning_market (
    as_of         DATE        NOT NULL PRIMARY KEY,
    target        DATE        NOT NULL,
    expected      DOUBLE      NOT NULL,
    moves         TEXT        NOT NULL,
    parts         TEXT        NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    created_at    DATETIME    NOT NULL,
    actual_return DOUBLE      NULL
)
""", """
CREATE TABLE IF NOT EXISTS morning_forecasts (
    ticker        VARCHAR(32) NOT NULL,
    as_of         DATE        NOT NULL,
    expected      DOUBLE      NOT NULL,
    follows       DOUBLE      NOT NULL,
    low_return    DOUBLE      NOT NULL,
    high_return   DOUBLE      NOT NULL,
    target_date   DATE        NULL,
    actual_return DOUBLE      NULL,
    inside        TINYINT     NULL,
    PRIMARY KEY (as_of, ticker)
)
"""]


class NotReady(Exception):
    """The overnight prices are not all in yet. A later start will have them."""


def ensure_schema(engine):
    with engine.begin() as c:
        for stmt in SCHEMA:
            c.execute(text(stmt))


# --- WORLD PRICES ------------------------------------------------------------

def parse_chart(d):
    """Daily closes by local trading date. Yahoo sometimes leaves the newest
    close blank for hours; the last traded price it gives alongside fills it."""
    offset = d["meta"].get("gmtoffset", 0)
    stamps = np.array(d["timestamp"], dtype="int64")
    days = pd.to_datetime(stamps + offset, unit="s").normalize()
    s = pd.Series(d["indicators"]["quote"][0]["close"], index=days, dtype=float)
    s = s.groupby(level=0).last()
    at, last = d["meta"].get("regularMarketTime"), d["meta"].get("regularMarketPrice")
    if at and last:
        day = pd.to_datetime(at + offset, unit="s").normalize()
        if day >= s.index[-1] and not np.isfinite(s.get(day, np.nan)):
            s[day] = float(last)
    return s


def fetch_world():
    out = {}
    for key, (symbol, _name, _group) in FACTORS.items():
        r = requests.get(f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}",
                         params={"range": "5y", "interval": "1d"},
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
        r.raise_for_status()
        out[key] = parse_chart(r.json()["chart"]["result"][0])
    return out


def overnight_moves(world, sessions, target):
    """For each Indian session, what each world price did before the next one.

    The US close used is the last one dated strictly before the Indian day, so
    it was public before that day's trading began.
    """
    sessions = pd.DatetimeIndex(sessions)
    nxt = sessions[1:].append(pd.DatetimeIndex([pd.Timestamp(target)]))
    out = {}
    for key, s in world.items():
        s = np.log(s.dropna())

        def before(days):
            i = s.index.searchsorted(days) - 1
            return np.where(i >= 0, s.to_numpy()[np.maximum(i, 0)], np.nan)
        out[key] = before(nxt) - before(sessions)
    return pd.DataFrame(out, index=sessions)


def check_ready(world, us_day):
    """Refuse a blank close, unless US shares have no entry at all that day.
    That is a US holiday: nothing moved, and a blank elsewhere is a placeholder."""
    if not any(us_day in world[k].index for k in ("sp", "inda") if k in world):
        return
    for key, s in world.items():
        if us_day in s.index and not np.isfinite(s[us_day]):
            raise NotReady(f"{FACTORS[key][1]}: no close yet for {us_day.date()}")


# --- MODEL -------------------------------------------------------------------

def expected_moves(x, moves):
    """Expected next move: for the typical stock, its parts, and for each stock.

    Session i may learn from outcomes up to session i-1, the last one known.
    """
    wide = x.pivot(index="date", columns="ticker", values="ret").reindex(moves.index)
    market = wide.median(axis=1)
    y = x.groupby("date")["next_ret"].median().reindex(moves.index).to_numpy(float)
    keys = list(moves.columns)
    X = np.c_[np.ones(len(moves)), moves.fillna(0.0).to_numpy(float)]
    parts = np.full(X.shape, np.nan)
    for i in range(WARMUP, len(moves)):
        past = np.arange(max(0, i - TRAIN), i)
        past = past[np.isfinite(y[past])]
        b = np.linalg.lstsq(X[past], np.clip(y[past], -0.03, 0.03), rcond=None)[0]
        parts[i] = X[i] * b
    parts = pd.DataFrame(parts, index=moves.index, columns=["usual", *keys])

    # How strongly each stock follows the market, pulled toward the average.
    r = wide.clip(-0.1, 0.1)
    roll = dict(window=BETA_DAYS, min_periods=60)
    cov = (r.mul(market, axis=0).rolling(**roll).mean()
           - r.rolling(**roll).mean().mul(market.rolling(**roll).mean(), axis=0))
    follows = (cov.div(market.rolling(**roll).var(ddof=0), axis=0) * 0.7 + 0.3).clip(0.2, 2)
    return parts, follows


def forecast(x, moves):
    """One row per stock and session: expected move, and the range around it."""
    parts, follows = expected_moves(x, moves)
    centre = follows.mul(parts.sum(axis=1, min_count=1), axis=0)
    at = pd.MultiIndex.from_frame(x[["date", "ticker"]])
    d = x.copy()
    d["follows"] = follows.stack().reindex(at).to_numpy()
    d["centre"] = centre.stack().reindex(at).fillna(0.0).to_numpy()
    d["next_ret"] = d["next_ret"] - d["centre"]
    f = nd.walk_forward(d)
    for col in ("low", "high", "naive_low", "naive_high", "actual"):
        f[col] = np.expm1(np.log1p(f[col]) + f["centre"])
    f["expected"] = np.expm1(f["centre"])
    return f, parts


def direction(expected, actual):
    """How often the direction was right, split by how clear the lean was."""
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    ok = np.isfinite(e) & np.isfinite(a) & (a != 0)
    e, a = e[ok], a[ok]
    right, size = (e > 0) == (a > 0), np.abs(e)
    out = {}
    for name, k in (("all", size >= 0), ("clear", size >= CLEAR),
                    ("slight", (size >= SLIGHT) & (size < CLEAR)), ("none", size < SLIGHT)):
        out[name] = {"n": int(k.sum()), "right": float(right[k].mean()) if k.any() else None}
    return out


def lean_of(expected):
    if abs(expected) < SLIGHT:
        return "none"
    return "clear" if abs(expected) >= CLEAR else "slight"


# --- TIMING ------------------------------------------------------------------

def window(as_of):
    """When an update from this session's close can be made: after the last US
    close before India's next session, and before that session opens."""
    target = nd.next_weekday(as_of)
    us_day = target - pd.Timedelta(days=1)
    while us_day.weekday() >= 5:
        us_day -= pd.Timedelta(days=1)
    start = datetime.combine(us_day.date(), US_CLOSED, timezone.utc)
    end = datetime.combine(target.date(), INDIA_OPENS, timezone.utc)
    return start, end, us_day, target


def decide(now, as_of, done):
    if as_of is None:
        return False, "no evening ranges to update"
    if done and done >= as_of:
        return False, f"already updated from the {as_of} close"
    start, end, _us, target = window(as_of)
    if now < start:
        return False, f"US markets have not closed; due after {start:%d %b %H:%M} UTC"
    if now >= end:
        return False, f"India has opened on {target.date()}; too late to call it a forecast"
    return True, f"{target.date()} has not opened yet"


def state(engine):
    with engine.connect() as c:
        as_of = c.execute(text("SELECT MAX(as_of) FROM next_day_forecasts")).scalar()
        done = c.execute(text("SELECT MAX(as_of) FROM morning_market")).scalar()
    return as_of, done


# --- RUN ---------------------------------------------------------------------

def run(engine, now=None):
    now = now or datetime.now(timezone.utc)
    as_of, done = state(engine)
    go, why = decide(now, as_of, done)
    if not go:
        print(f"[morning] Nothing to do: {why}.")
        return 0
    _start, _end, us_day, target = window(as_of)
    world = fetch_world()
    check_ready(world, us_day)

    x = nd.build_features(nd.load_prices(engine, LOAD_DAYS), nd.load_results(engine, LOAD_DAYS))
    sessions = np.sort(x["date"].unique())
    if pd.Timestamp(sessions[-1]).date() != as_of:
        print(f"[morning] Newest prices are {pd.Timestamp(sessions[-1]).date()}, "
              f"ranges are from {as_of}. Writing nothing.")
        return 0
    moves = overnight_moves(world, sessions, target)
    f, parts = forecast(x, moves)
    f = f[f["date"] == pd.Timestamp(as_of)]
    last = parts.iloc[-1]
    shown = {k: {"move": float(np.expm1(moves[k].iloc[-1])),
                 "traded": bool(us_day in world[k].dropna().index)} for k in FACTORS}

    created = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    rows = [{"t": r.ticker, "a": as_of, "e": float(r.expected), "f": float(r.follows),
             "l": float(r.low), "h": float(r.high)} for r in f.itertuples()
            if np.isfinite(r.follows)]
    # One transaction, market row last checked first: an update stands once made.
    with engine.begin() as c:
        c.execute(text("INSERT INTO morning_market (as_of, target, expected, moves, parts, "
                       "model_version, created_at) VALUES (:a, :t, :e, :m, :p, :v, :now)"),
                  {"a": as_of, "t": target.date(), "e": float(np.expm1(last.sum())),
                   "m": json.dumps(shown), "p": json.dumps({k: float(v) for k, v in last.items()}),
                   "v": MODEL_VERSION, "now": created})
        c.execute(text("INSERT INTO morning_forecasts (ticker, as_of, expected, follows, "
                       "low_return, high_return) VALUES (:t, :a, :e, :f, :l, :h)"), rows)
    print(f"[morning] {len(rows)} stocks for {target.date()}. Typical stock "
          f"{np.expm1(last.sum()):+.2%}: "
          + ", ".join(f"{FACTORS[k][1]} {v['move']:+.1%}" for k, v in shown.items()))
    return len(rows)


def score(engine):
    """Grade finished mornings the same way the evening ranges are graded."""
    since = (datetime.now() - timedelta(days=45)).date()
    with engine.connect() as c:
        pending = pd.read_sql(text(
            "SELECT ticker, as_of, low_return, high_return, low_return AS naive_low, "
            "high_return AS naive_high FROM morning_forecasts "
            "WHERE actual_return IS NULL AND as_of >= :s"), c, params={"s": since})
        if pending.empty:
            print("[morning] Nothing to grade.")
            return 0
        prices = pd.read_sql(text(
            "SELECT ticker, date, close FROM daily_stock_data "
            "WHERE date >= :s AND ticker IN :t").bindparams(bindparam("t", expanding=True)),
            c, params={"s": pending["as_of"].min(), "t": pending["ticker"].unique().tolist()})
    rows = nd.grade(pending, prices)
    if rows:
        with engine.begin() as c:
            c.execute(text("UPDATE morning_forecasts SET target_date = :target, "
                           "actual_return = :actual, inside = :inside "
                           "WHERE ticker = :ticker AND as_of = :as_of AND actual_return IS NULL"),
                      [{k: r[k] for k in ("target", "actual", "inside", "ticker", "as_of")}
                       for r in rows])
            for day, g in pd.DataFrame(rows).groupby("as_of"):
                c.execute(text("UPDATE morning_market SET actual_return = :r "
                               "WHERE as_of = :a AND actual_return IS NULL"),
                          {"r": float(g["actual"].median()), "a": day})
    print(f"[morning] Graded {len(rows)}.")
    return len(rows)


def backtest(engine):
    x = nd.build_features(nd.load_prices(engine, 1850), nd.load_results(engine, 1850))
    sessions = np.sort(x["date"].unique())
    f, _ = forecast(x, overnight_moves(fetch_world(), sessions, nd.next_weekday(sessions[-1])))
    f = f.dropna(subset=["actual"])
    evening = nd.walk_forward(x).dropna(subset=["actual"])
    s, e = nd.summarise(f), nd.summarise(evening[evening["date"].isin(f["date"])])
    d = direction(f["expected"], f["actual"])
    half = f["date"] > f["date"].quantile(0.5)
    out = {"measured_on": str(datetime.now().date()), "days": s["days"],
           "coverage": round(s["coverage"], 4), "half_width": round(s["half_width"], 4),
           "worst_day": round(s["worst_day"], 4),
           "evening_coverage": round(e["coverage"], 4),
           "evening_half_width": round(e["half_width"], 4),
           "direction": {k: {"n": v["n"], "right": round(v["right"], 3)} for k, v in d.items()}}
    print(json.dumps(out, indent=2))
    for name, k in (("older half", ~half), ("newer half", half)):
        print(name, {a: round(b["right"], 3) for a, b in
                     direction(f["expected"][k], f["actual"][k]).items()})
    print("always guessing 'down' is right", round(float((f["actual"] < 0).mean()), 3))
    print("average miss", round(float((f["actual"] - f["expected"]).abs().mean()), 5),
          "vs same-as-today", round(float(f["actual"].abs().mean()), 5))
    return out


# --- READ --------------------------------------------------------------------

def _read(engine, sql, params=None):
    """Before the first morning run the tables do not exist. That is not an error."""
    try:
        with engine.connect() as c:
            return [dict(r) for r in c.execute(text(sql), params or {}).mappings()]
    except SQLAlchemyError as e:
        print(f"morning: {type(e).__name__}: {str(e)[:120]}")
        return []


def explain(market, follows=1.0):
    """The stored reasoning, in the groups a reader can follow."""
    moves, parts = json.loads(market["moves"]), json.loads(market["parts"])
    drivers = []
    for group, label in (("us", "US share markets"), ("oil", "Oil price")):
        keys = [k for k, v in FACTORS.items() if v[2] == group]
        lead = keys[0]
        drivers.append({"key": group, "label": label,
                        "move": moves[lead]["move"], "traded": moves[lead]["traded"],
                        "effect": sum(parts[k] for k in keys) * follows,
                        "details": [{"label": FACTORS[k][1], "move": moves[k]["move"]}
                                    for k in keys]})
    return drivers, parts["usual"] * follows


def latest_market(engine, as_of):
    rows = _read(engine, "SELECT * FROM morning_market WHERE as_of = :a", {"a": as_of})
    return rows[0] if rows else None


def for_ticker(engine, ticker, as_of, base_close):
    """This morning's update for one stock, or None if there is none (yet)."""
    market = latest_market(engine, as_of)
    rows = market and _read(engine, "SELECT * FROM morning_forecasts "
                                    "WHERE ticker = :t AND as_of = :a", {"t": ticker, "a": as_of})
    if not rows:
        return None
    r = rows[0]
    drivers, usual = explain(market, float(r["follows"]))
    e, lo, hi = (float(r[k]) for k in ("expected", "low_return", "high_return"))
    return {"target": str(market["target"]), "expected_return": e, "best": base_close * (1 + e),
            "low_return": lo, "high_return": hi,
            "low": base_close * (1 + lo), "high": base_close * (1 + hi),
            "lean": lean_of(e), "follows": float(r["follows"]),
            "drivers": drivers, "usual": usual, "made_at": str(market["created_at"])}


# A search feed is mostly price widgets and "get rich" articles. For the few
# headlines shown as background to a forecast, keep to known newsrooms.
NEWSROOMS = re.compile(
    r"reuters|bloomberg|cnbc|bbc|financial times|wall street journal|associated press|ap news"
    r"|guardian|new york times|cnn|al jazeera|marketwatch|barron|economic times|times of india"
    r"|moneycontrol|mint|business standard|business ?line|financial express|ndtv|the hindu"
    r"|indian express|hindustan times|business today|india today|economist", re.I)


def headlines(engine, group, since, until, n=3):
    """World news from the hours the move happened in. Chosen by newsroom and
    time, never by whether they agree with the move: that would be a story."""
    rows = []
    for topic in TOPICS[group]:
        rows += _read(engine, "SELECT title, publisher, url, published_at FROM macro_news "
                              "WHERE topic = :t AND published_at BETWEEN :a AND :b "
                              "ORDER BY published_at DESC LIMIT 40",
                      {"t": topic, "a": since, "b": until})
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: str(r["published_at"]), reverse=True):
        who = r["publisher"] or ""
        title = r["title"].removesuffix(f" - {who}").strip()
        if NEWSROOMS.search(who) and not nf.NOISE.search(title) and title not in seen:
            seen.add(title)
            out.append({**r, "title": title, "published_at": str(r["published_at"])})
    return out[:n]


def outlook(engine):
    """The home page: what is expected next session, and why."""
    with engine.connect() as c:
        as_of = c.execute(text("SELECT MAX(as_of) FROM next_day_forecasts")).scalar()
    if not as_of:
        return {"available": False, "record": record(engine)}
    day = pd.Timestamp(as_of).date()
    start, end, _us, target = window(day)
    out = {"available": True, "as_of": str(day), "target": str(target.date()),
           "awaiting_grade": nd.target_already_closed(day),
           "update_from": start.isoformat(), "update_until": end.isoformat(),
           "market": None, "record": record(engine)}
    market = latest_market(engine, as_of)
    if market:
        drivers, usual = explain(market)
        since = datetime.combine(day, time(10, 0))
        for d in drivers:
            d["headlines"] = headlines(engine, d["key"], since, market["created_at"])
        e = float(market["expected"])
        out["market"] = {"expected_return": e, "lean": lean_of(e), "drivers": drivers,
                         "usual": usual, "made_at": str(market["created_at"])}
    names = {f"t{i}": t for i, t in enumerate(FAMILIAR)}
    marks = ", ".join(f":{k}" for k in names)
    rows = _read(engine, f"SELECT f.ticker, f.base_close, f.low_return, f.high_return, "
                         f"r.company_name FROM next_day_forecasts f "
                         f"LEFT JOIN ticker_registry r ON r.ticker = f.ticker "
                         f"WHERE f.as_of = :a AND f.ticker IN ({marks})", {"a": as_of, **names})
    updated = {r["ticker"]: r for r in (_read(
        engine, f"SELECT ticker, expected, low_return, high_return FROM morning_forecasts "
                f"WHERE as_of = :a AND ticker IN ({marks})", {"a": as_of, **names}) if market else [])}
    out["familiar"] = []
    for r in sorted(rows, key=lambda r: FAMILIAR.index(r["ticker"])):
        m = updated.get(r["ticker"])
        base, src = float(r["base_close"]), m or r
        e = float(m["expected"]) if m else None
        out["familiar"].append({
            "ticker": r["ticker"], "name": r["company_name"], "base_close": base,
            "low": base * (1 + float(src["low_return"])),
            "high": base * (1 + float(src["high_return"])),
            "expected_return": e, "best": base * (1 + e) if m else None,
            "lean": lean_of(e) if m else None})
    return out


def record(engine):
    rows = _read(engine, "SELECT expected, actual_return, inside, as_of FROM morning_forecasts "
                         "WHERE actual_return IS NOT NULL")
    live = None
    if rows:
        f = pd.DataFrame(rows)
        live = {"days": int(f["as_of"].nunique()), "n": len(f),
                "coverage": float(f["inside"].astype(float).mean()),
                "direction": direction(f["expected"], f["actual_return"])}
    return {"backtest": BACKTEST, "live": live}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Morning update from overnight world prices")
    for flag in ("run", "due", "score", "backtest"):
        ap.add_argument(f"--{flag}", action="store_true")
    args = ap.parse_args()
    eng = get_engine()
    if args.backtest:
        backtest(eng)
    elif args.due or args.run or args.score:
        ensure_schema(eng)
        if args.due:
            go, why = decide(datetime.now(timezone.utc), *state(eng))
            print(f"run={'true' if go else 'false'}")
            print(why, file=sys.stderr)
        if args.score or args.run:
            score(eng)
        if args.run:
            try:
                run(eng)
            except NotReady as e:
                print(f"[morning] {e}. A later start will try again.")
    else:
        ap.print_help()
