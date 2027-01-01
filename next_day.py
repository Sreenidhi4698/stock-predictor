"""
Next-day price ranges, graded every night.

The goal
--------
Tomorrow's close should land inside the predicted range 90% of the time. Once
that holds, getting better means making the range narrower, not wider.

Why a range and not a price
---------------------------
Measured on this project's own data (884 sessions, Jun 2023 - Dec 2026):
  * simple rules call next-day direction right 48-51% of the time
  * a fitted next-day point forecast had a LARGER average error than simply
    saying "same as today"
So the best single guess is today's close, and no direction is implied. How far
a price is likely to move, unlike which way, is genuinely predictable: volatile
days cluster.

How the range is made
---------------------
1. A regression predicts the size of tomorrow's move from how much this stock
   and the whole market have been moving over the last 1 to 60 sessions.
   It also knows whether the company is about to report results or just has.
   Price-only ranges (range-v1) held only 65% of closes right after results.
2. Past errors, scaled by that prediction, say how many multiples of it are
   needed to contain 90% of outcomes.
3. After each session the multiples shift according to how many stocks fell
   outside. That is the learning step, and it is deliberately slow: one wild day
   should not redraw every range.

Everything is recomputed from stored prices on each run, so there is no hidden
state to lose. A naive range (40-day volatility, no learning) is logged beside
it, because "90%" means little without something to beat.

CLI
---
    py -3.13 next_day.py --run         # score what has matured, then forecast
    py -3.13 next_day.py --scorecard
    py -3.13 next_day.py --backtest
"""
import argparse
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sqlalchemy import bindparam, text
from sqlalchemy.exc import SQLAlchemyError

import company_events as ce
from db import get_engine

MODEL_VERSION = "range-v2"     # v2 (1 Jan 2027): knows results dates
COVERAGE = 0.90
TAIL = (1 - COVERAGE) / 2

TRAIN_DAYS = 500          # sessions the regression learns from
CALIB_DAYS = 250          # sessions of past errors that set the multiples
BURN_DAYS = 120           # fewest sessions of errors before ranges are issued
REFIT_EVERY = 21
ADAPT = 0.02              # how far one session's misses move the multiples
MIN_HISTORY = 60          # sessions a stock needs before it gets a range
LOAD_DAYS = 1400          # calendar days that cover all of the above

# A move this large is usually real, but it is also what a split looks like
# before the price history is restated. Wait for the restatement before scoring.
SUSPECT_MOVE = 0.20
SUSPECT_WAIT_BARS = 3

IST = timezone(timedelta(hours=5, minutes=30))

# From --backtest. Shown in the UI until there is a live record to show.
BACKTEST = {"measured_on": "2027-01-01", "days": 582, "coverage": 0.9008,
            "half_width": 0.0349, "naive_coverage": 0.8982,
            "naive_half_width": 0.0362, "worst_day": 0.2549}

SCHEMA = """
CREATE TABLE IF NOT EXISTS next_day_forecasts (
    ticker        VARCHAR(32) NOT NULL,
    as_of         DATE        NOT NULL,
    base_close    DOUBLE      NOT NULL,
    low_return    DOUBLE      NOT NULL,
    high_return   DOUBLE      NOT NULL,
    naive_low     DOUBLE      NULL,
    naive_high    DOUBLE      NULL,
    model_version VARCHAR(32) NOT NULL,
    created_at    DATETIME    NOT NULL,
    target_date   DATE        NULL,
    actual_return DOUBLE      NULL,
    inside        TINYINT     NULL,
    naive_inside  TINYINT     NULL,
    PRIMARY KEY (ticker, as_of),
    KEY idx_as_of (as_of)
)
"""


def ensure_schema(engine):
    with engine.begin() as c:
        c.execute(text(SCHEMA))


# --- MODEL -------------------------------------------------------------------

FEATURES = ["abs_1", "abs_3", "abs_10", "abs_60", "hl_1", "hl_5",
            "mkt_abs_1", "mkt_abs_5", "mkt_ret_1", "mkt_vol",
            "res_next", "res_today", "res_next_vol", "res_today_vol"]


def next_weekday(d):
    d = pd.Timestamp(d) + pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d


def flag_results(d, results):
    """Mark sessions with results due before the next close, or out that day.

    Only dates announced by that session's own close count. Results on a
    Saturday land on Monday's price, so they belong to Friday's forecast.
    """
    d["res_next"] = d["res_today"] = 0.0
    if results is not None and len(results):
        sessions = pd.DatetimeIndex(np.sort(d["date"].unique()))
        ahead = sessions.append(pd.DatetimeIndex([next_weekday(sessions[-1])]))
        r = results.copy()
        r["meeting_date"] = pd.to_datetime(r["meeting_date"])
        r["announced_at"] = pd.to_datetime(r["announced_at"])
        at = ahead.searchsorted(r["meeting_date"])      # first session >= meeting
        upcoming = r[(at > 0) & (at < len(ahead))].copy()
        upcoming["date"] = ahead[at[(at > 0) & (at < len(ahead))] - 1]
        same_day = r.assign(date=r["meeting_date"])
        index = pd.MultiIndex.from_frame(d[["ticker", "date"]])
        for col, q in (("res_next", upcoming), ("res_today", same_day)):
            q = q[q["announced_at"] <= q["date"] + pd.Timedelta(hours=15, minutes=30)]
            d[col] = index.isin(pd.MultiIndex.from_frame(q[["ticker", "date"]])).astype(float)
    # Results shake a jumpy stock by more than a calm one.
    d["res_next_vol"] = d["res_next"] * d["abs_60"]
    d["res_today_vol"] = d["res_today"] * d["abs_60"]
    return d


def build_features(px, results=None):
    """One row per stock and session, using nothing later than that session.

    `next_ret` is the outcome and is NaN on each stock's latest bar.
    """
    d = px.copy()
    d["date"] = pd.to_datetime(d["date"])
    cols = ["open", "high", "low", "close"]
    d[cols] = d[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    d = d[(d[cols] > 0).all(axis=1)].sort_values(["ticker", "date"]).reset_index(drop=True)

    by = d.groupby("ticker")
    d["ret"] = np.log(d["close"] / by["close"].shift(1))
    d["next_ret"] = d.groupby("ticker")["ret"].shift(-1)
    d["bars"] = by.cumcount()
    d["abs_1"] = d["ret"].abs().clip(upper=0.25)
    d["hl_1"] = np.sqrt(np.log(d["high"] / d["low"]).clip(lower=0) ** 2 / (4 * np.log(2)))

    def smooth(col, halflife):
        return d.groupby("ticker")[col].transform(
            lambda s: s.ewm(halflife=halflife, min_periods=20).mean())
    d["abs_3"] = smooth("abs_1", 2)
    d["abs_10"] = smooth("abs_1", 8)
    d["abs_60"] = smooth("abs_1", 45)
    d["hl_5"] = smooth("hl_1", 3)
    d["naive_scale"] = d.groupby("ticker")["ret"].transform(
        lambda s: s.rolling(40, min_periods=30).std())

    mkt = d.groupby("date").agg(mkt_abs_1=("abs_1", "median"), m=("ret", "median"))
    mkt["mkt_abs_5"] = mkt["mkt_abs_1"].ewm(halflife=3).mean()
    mkt["mkt_ret_1"] = mkt["m"].abs()
    mkt["mkt_vol"] = np.sqrt((mkt["m"] ** 2).ewm(halflife=10).mean())
    d = d.merge(mkt.drop(columns="m"), left_on="date", right_index=True, how="left")
    d = flag_results(d, results)

    d = d.dropna(subset=FEATURES + ["naive_scale"])
    return d[(d["bars"] >= MIN_HISTORY) & (d["naive_scale"] > 0)].reset_index(drop=True)


def walk_forward(x, train_days=TRAIN_DAYS):
    """Range for every session that has enough history behind it.

    Each range uses only outcomes known when it was made. An outcome for session
    i is the close of i+1, so a forecast made on session i may learn from i-1
    at the latest.
    """
    x = x.copy()
    days = pd.DatetimeIndex(x["date"].unique()).sort_values()
    day = days.get_indexer(x["date"])
    X = np.c_[np.ones(len(x)), x[FEATURES].to_numpy(float)]
    y = x["next_ret"].to_numpy(float)
    size = np.clip(np.abs(y), None, 0.25)
    weight = 1 / np.maximum(x["abs_60"].to_numpy(float), 0.004)
    known = np.isfinite(y)

    scale = np.full(len(x), np.nan)
    for start in range(train_days + 1, len(days), REFIT_EVERY):
        fit = known & (day < start - 1) & (day >= start - 1 - train_days)
        use = (day >= start) & (day < start + REFIT_EVERY)
        beta = np.linalg.lstsq(X[fit] * weight[fit, None], size[fit] * weight[fit],
                               rcond=None)[0]
        scale[use] = np.maximum(X[use] @ beta, 0.003)

    naive_scale = x["naive_scale"].to_numpy(float)
    rows_of = [np.flatnonzero(day == i) for i in range(len(days))]
    out = {k: np.full(len(x), np.nan) for k in ("low", "high", "naive_low", "naive_high")}
    lo_tail = hi_tail = TAIL
    first = train_days + 1
    for i in range(first + BURN_DAYS, len(days)):
        past = np.concatenate(rows_of[max(first, i - CALIB_DAYS):i])
        past = past[known[past]]
        now = rows_of[i]
        z = y[past] / scale[past]
        lo, hi = np.quantile(z, [lo_tail, 1 - hi_tail])
        out["low"][now], out["high"][now] = lo * scale[now], hi * scale[now]
        nlo, nhi = np.quantile(y[past] / naive_scale[past], [TAIL, 1 - TAIL])
        out["naive_low"][now] = nlo * naive_scale[now]
        out["naive_high"][now] = nhi * naive_scale[now]

        # Learn from this session's misses. They are known only after the next
        # close, which is before the next iteration's forecast is made.
        seen = now[known[now]]
        if len(seen):
            lo_tail += ADAPT * (TAIL - (y[seen] < out["low"][seen]).mean())
            hi_tail += ADAPT * (TAIL - (y[seen] > out["high"][seen]).mean())
            lo_tail, hi_tail = np.clip([lo_tail, hi_tail], 0.002, 0.2)

    for k, v in out.items():
        x[k] = np.expm1(v)
    x["actual"] = np.expm1(y)
    return x[np.isfinite(out["low"])]


def summarise(f):
    """Coverage and width for scored ranges, ours and the naive one."""
    f = f.dropna(subset=["actual"])
    inside = (f["actual"] >= f["low"]) & (f["actual"] <= f["high"])
    naive = (f["actual"] >= f["naive_low"]) & (f["actual"] <= f["naive_high"])
    daily = inside.groupby(f["date"]).mean()
    return {"days": int(f["date"].nunique()), "n": int(len(f)),
            "coverage": float(inside.mean()),
            "half_width": float((f["high"] - f["low"]).mean() / 2),
            "naive_coverage": float(naive.mean()),
            "naive_half_width": float((f["naive_high"] - f["naive_low"]).mean() / 2),
            "worst_day": float(daily.min()),
            "days_above_80": float((daily >= 0.8).mean()),
            "results_coverage": float(inside[(f["res_next"] > 0) | (f["res_today"] > 0)].mean())}


# --- NIGHTLY -----------------------------------------------------------------

def load_prices(engine, days=LOAD_DAYS):
    return pd.read_sql(
        text("SELECT ticker, date, open, high, low, close FROM daily_stock_data "
             "WHERE date >= :since"),
        engine, params={"since": (datetime.now() - timedelta(days=days)).date()})


def load_results(engine, days=LOAD_DAYS):
    """Results dates, or None. Without them the ranges are range-v1's, which is
    worse around results but better than issuing none."""
    try:
        return ce.load_results(engine, (datetime.now() - timedelta(days=days)).date())
    except SQLAlchemyError as e:
        print(f"[next-day] No results dates ({type(e).__name__}); using prices only.")
        return None


def target_already_closed(as_of, now=None):
    """Whether a session after `as_of` has already finished.

    If it has, the answer is public and a range written now is not a forecast.
    Holidays are not known here, so after one this can refuse a range that would
    have been fair; the previous run will have written it already.
    """
    now = (now or datetime.now(IST)).astimezone(IST)
    d = as_of + timedelta(days=1)
    while d <= now.date():
        closed = d < now.date() or (now.hour, now.minute) >= (15, 30)
        if d.weekday() < 5 and closed:
            return True
        d += timedelta(days=1)
    return False


def make_forecasts(engine, now=None):
    px = load_prices(engine)
    f = walk_forward(build_features(px, load_results(engine)))
    if f.empty:
        raise SystemExit("[next-day] Not enough price history to issue ranges.")
    latest = pd.to_datetime(px["date"]).max()
    f = f[f["date"] == latest]
    as_of = latest.date()
    if target_already_closed(as_of, now):
        print(f"[next-day] Latest bar is {as_of} and a later session has closed. "
              f"Writing nothing: it would not be a forecast.")
        return 0

    created = datetime.now(timezone.utc).replace(tzinfo=None)   # as on the runner
    rows = [{"ticker": r.ticker, "as_of": as_of, "base": float(r.close),
             "low": float(r.low_ret), "high": float(r.high_ret),
             "nlow": float(r.naive_low), "nhigh": float(r.naive_high),
             "v": MODEL_VERSION, "now": created}
            for r in f.drop(columns=["low", "high"]).assign(
                low_ret=f["low"], high_ret=f["high"]).itertuples()]
    # The first range for a session stands. A rerun must not revise it.
    with engine.begin() as c:
        c.execute(text("""
            INSERT IGNORE INTO next_day_forecasts
                (ticker, as_of, base_close, low_return, high_return,
                 naive_low, naive_high, model_version, created_at)
            VALUES (:ticker, :as_of, :base, :low, :high, :nlow, :nhigh, :v, :now)
        """), rows)
    near = int(((f["res_next"] > 0) | (f["res_today"] > 0)).sum())
    print(f"[next-day] Ranges for {len(rows)} stocks from the {as_of} close, "
          f"{near} widened for results; "
          f"typical range +/-{(f['high'] - f['low']).median() / 2:.1%}.")
    return len(rows)


def grade(pending, prices):
    """Match each open range to the next close. Returns rows ready to store.

    The return is taken between two bars of the current history, never against
    the close stored with the forecast: after a split that one is on the old
    price scale and every outcome would look like a crash.
    """
    prices = prices.sort_values(["ticker", "date"])
    bars = {t: (list(g["date"]), g["close"].astype(float).to_numpy())
            for t, g in prices.groupby("ticker")}
    out = []
    for r in pending.itertuples():
        dates, close = bars.get(r.ticker, ([], None))
        if r.as_of not in dates:
            continue
        i = dates.index(r.as_of)
        if i + 1 >= len(dates):
            continue
        actual = close[i + 1] / close[i] - 1
        if abs(actual) > SUSPECT_MOVE and len(dates) - 1 - i < SUSPECT_WAIT_BARS:
            continue
        out.append({"ticker": r.ticker, "as_of": r.as_of, "target": dates[i + 1],
                    "actual": float(actual),
                    "inside": int(r.low_return <= actual <= r.high_return),
                    "naive": int(r.naive_low <= actual <= r.naive_high)})
    return out


def score_matured(engine):
    since = (datetime.now() - timedelta(days=45)).date()
    pending = pd.read_sql(text(
        "SELECT ticker, as_of, low_return, high_return, naive_low, naive_high "
        "FROM next_day_forecasts WHERE actual_return IS NULL AND as_of >= :s"),
        engine, params={"s": since})
    if pending.empty:
        print("[next-day] No open ranges to score.")
        return 0
    prices = pd.read_sql(text(
        "SELECT ticker, date, close FROM daily_stock_data "
        "WHERE date >= :s AND ticker IN :t").bindparams(bindparam("t", expanding=True)),
        engine, params={"s": pending["as_of"].min(), "t": pending["ticker"].unique().tolist()})
    rows = grade(pending, prices)
    if rows:
        with engine.begin() as c:
            c.execute(text("""
                UPDATE next_day_forecasts
                   SET target_date = :target, actual_return = :actual,
                       inside = :inside, naive_inside = :naive
                 WHERE ticker = :ticker AND as_of = :as_of AND actual_return IS NULL
            """), rows)
        print(f"[next-day] Scored {len(rows)}: "
              f"{np.mean([r['inside'] for r in rows]):.1%} landed inside.")
    return len(rows)


# --- READ --------------------------------------------------------------------

def scorecard(engine, recent=30):
    """The live record. Plain SQL, so the API can serve it cheaply."""
    with engine.connect() as c:
        days = c.execute(text("""
            SELECT as_of, COUNT(*) n, AVG(inside) coverage,
                   AVG(high_return - low_return) / 2 half_width,
                   AVG(naive_inside) naive_coverage,
                   AVG(naive_high - naive_low) / 2 naive_half_width
              FROM next_day_forecasts WHERE actual_return IS NOT NULL
             GROUP BY as_of ORDER BY as_of DESC""")).mappings().fetchall()
    base = {"target": COVERAGE, "backtest": BACKTEST, "model_version": MODEL_VERSION}
    if not days:
        return {**base, "status": "no_data"}
    n = sum(int(d["n"]) for d in days)

    def mean(key):
        return sum(float(d[key]) * int(d["n"]) for d in days) / n
    return {**base, "status": "ok", "n": n, "days": len(days),
            **{k: mean(k) for k in ("coverage", "half_width",
                                    "naive_coverage", "naive_half_width")},
            "worst_day": min(float(d["coverage"]) for d in days),
            "recent": [{"as_of": str(d["as_of"]), "n": int(d["n"]),
                        "coverage": float(d["coverage"])} for d in days[:recent]]}


def upcoming_results(engine, ticker, as_of, model_version):
    """The next results date, and whether the current range allowed for it."""
    try:
        with engine.connect() as c:
            row = c.execute(text("""
                SELECT meeting_date, announced_at FROM results_dates
                 WHERE ticker = :t AND meeting_date >= :d
                 ORDER BY meeting_date LIMIT 1"""), {"t": ticker, "d": as_of}).fetchone()
    except SQLAlchemyError:
        return None
    if not row:
        return None
    meeting, as_of = pd.Timestamp(row[0]), pd.Timestamp(as_of)
    return {"date": str(meeting.date()),
            "widened": bool(model_version != "range-v1" and meeting <= next_weekday(as_of)
                            and pd.Timestamp(row[1]) <= as_of + pd.Timedelta(hours=15, minutes=30))}


def for_ticker(engine, ticker, history=10):
    """The newest range for one stock, and how its recent ones turned out."""
    with engine.connect() as c:
        rows = c.execute(text("""
            SELECT as_of, base_close, low_return, high_return, target_date,
                   actual_return, inside, model_version
              FROM next_day_forecasts WHERE ticker = :t
             ORDER BY as_of DESC LIMIT :n"""),
            {"t": ticker, "n": history + 1}).mappings().fetchall()
        newest = c.execute(text("SELECT MAX(as_of) FROM next_day_forecasts")).scalar()
        total = c.execute(text(
            "SELECT COUNT(*), AVG(inside) FROM next_day_forecasts "
            "WHERE ticker = :t AND actual_return IS NOT NULL"), {"t": ticker}).fetchone()
    if not rows or rows[0]["as_of"] != newest:
        # An old range would read as a current one, so say there is none.
        return {"ticker": ticker, "available": False, "target": COVERAGE}

    def prices(r):
        base = float(r["base_close"])
        return {"as_of": str(r["as_of"]), "base_close": base,
                "low": base * (1 + float(r["low_return"])),
                "high": base * (1 + float(r["high_return"])),
                "low_return": float(r["low_return"]),
                "high_return": float(r["high_return"])}
    scored = [{**prices(r), "target_date": str(r["target_date"]),
               "actual": float(r["base_close"]) * (1 + float(r["actual_return"])),
               "actual_return": float(r["actual_return"]), "inside": bool(r["inside"])}
              for r in rows if r["actual_return"] is not None]
    return {"ticker": ticker, "available": True, "target": COVERAGE,
            # True between the market close and the nightly run that grades it.
            "awaiting_grade": target_already_closed(pd.Timestamp(rows[0]["as_of"]).date()),
            "forecast": prices(rows[0]), "history": scored[:history],
            "results": upcoming_results(engine, ticker, rows[0]["as_of"],
                                        rows[0]["model_version"]),
            "scored": int(total[0]),
            "coverage": float(total[1]) if total[1] is not None else None}


def print_scorecard(engine):
    s = scorecard(engine)
    if s["status"] != "ok":
        print("[next-day] No ranges scored yet.")
        return
    print(f"[next-day] {s['n']:,} ranges over {s['days']} sessions: "
          f"{s['coverage']:.1%} inside (goal {COVERAGE:.0%}), +/-{s['half_width']:.2%}. "
          f"Naive: {s['naive_coverage']:.1%} at +/-{s['naive_half_width']:.2%}. "
          f"Worst session {s['worst_day']:.1%}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Next-day price ranges")
    ap.add_argument("--run", action="store_true", help="score, then forecast")
    ap.add_argument("--scorecard", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    args = ap.parse_args()
    eng = get_engine()
    if args.backtest:
        for k, v in summarise(walk_forward(build_features(
                load_prices(eng, 3000), load_results(eng, 3000)))).items():
            print(f"  {k:<18}{v:.4f}" if isinstance(v, float) else f"  {k:<18}{v}")
    elif args.run:
        ensure_schema(eng)
        score_matured(eng)
        make_forecasts(eng)
        print_scorecard(eng)
    elif args.scorecard:
        print_scorecard(eng)
    else:
        ap.print_help()
