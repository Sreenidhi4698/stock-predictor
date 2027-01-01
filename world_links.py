"""
Which world events move which stocks, measured rather than assumed.

The old version was a hand-written map: "oil matters to Energy". This measures
it. For each stock, over the last five years of weekly moves: when oil rose,
did this stock do better or worse than the average stock?

What counts as a link
---------------------
With ~500 stocks and 7 world prices there are 3,500 pairs, so about 175 would
look convincing by luck alone. A link is kept only if
  * it survives a false-discovery limit of 5% across all pairs, and
  * it points the same way in the older and the newer half of the data.
Stocks with no link of their own can take their industry's, held to the same
two tests, unless their own history points the other way.

What was found (1 Jan 2027)
---------------------------
81 links over 72 stocks, nearly all to oil, gold, copper or US tech shares.
Interest rates and the rupee gave one stock each, and a daily index of war news
(Caldara & Iacoviello, tested by hand) none: those move the whole market
together. War reaches single stocks mainly through the oil price.

These are past averages of moves in the SAME week. They say what tends to happen
if oil moves, not that oil will move, so they are not forecasts.

CLI
---
    py -3.13 world_links.py --update
    py -3.13 world_links.py --show INDIGO.NS
"""
import argparse
from datetime import datetime, timedelta, timezone
from math import erf, sqrt

import numpy as np
import pandas as pd
import requests
from sqlalchemy import text

from company_events import ensure_schema as ensure_checks, record_check
from db import get_engine

# key -> (label, Yahoo symbol, the move an effect is quoted for, its wording)
FACTORS = {
    "oil":    ("Oil", "BZ=F", 0.10, "rises 10%"),
    "gold":   ("Gold", "GC=F", 0.10, "rises 10%"),
    "copper": ("Copper", "HG=F", 0.10, "rises 10%"),
    "natgas": ("Natural gas", "NG=F", 0.10, "rises 10%"),
    "nasdaq": ("US tech shares", "^IXIC", 0.10, "rise 10%"),
    "usdinr": ("The dollar", "INR=X", 0.02, "rises 2% against the rupee"),
    "us10y":  ("US interest rates", "^TNX", 0.25, "rise a quarter point"),
}
IN_POINTS = {"us10y"}          # quoted in % points, so changes are differences
FDR = 0.05
MIN_WEEKS = 104
MIN_PEERS = 4

SCHEMA = ["""
CREATE TABLE IF NOT EXISTS world_links (
    ticker  VARCHAR(32)  NOT NULL,
    factor  VARCHAR(16)  NOT NULL,
    basis   VARCHAR(16)  NOT NULL,
    peers   VARCHAR(128) NULL,
    effect  DOUBLE       NOT NULL,
    t_stat  DOUBLE       NOT NULL,
    weeks   INT          NOT NULL,
    as_of   DATE         NOT NULL,
    PRIMARY KEY (ticker, factor)
)
""", """
CREATE TABLE IF NOT EXISTS world_moves (
    factor    VARCHAR(16) NOT NULL PRIMARY KEY,
    as_of     DATE        NOT NULL,
    level     DOUBLE      NOT NULL,
    week_move DOUBLE      NOT NULL
)
"""]


def ensure_schema(engine):
    ensure_checks(engine)
    with engine.begin() as c:
        for stmt in SCHEMA:
            c.execute(text(stmt))


# --- MEASURE -----------------------------------------------------------------

def fetch_factor(symbol):
    r = requests.get(f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}",
                     params={"range": "5y", "interval": "1d"},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    r.raise_for_status()
    d = r.json()["chart"]["result"][0]
    s = pd.Series(d["indicators"]["quote"][0]["close"],
                  index=pd.to_datetime(d["timestamp"], unit="s").normalize(), dtype=float)
    return s.dropna().groupby(level=0).last()


def change(series, key):
    return series.diff() if key in IN_POINTS else np.log(series).diff()


def sensitivity(y, factor, market):
    """Effect of the factor on y beyond the market's own move, with a t-stat
    that allows for some weeks being wilder than others."""
    ok = y.notna() & factor.notna() & market.notna()
    n = int(ok.sum())
    if n < MIN_WEEKS // 2:
        return np.nan, np.nan, n
    A = np.c_[np.ones(n), market[ok], factor[ok]]
    inv = np.linalg.pinv(A.T @ A)
    b = inv @ A.T @ y[ok].to_numpy()
    e = (y[ok].to_numpy() - A @ b)[:, None]
    var = (inv @ ((A * e).T @ (A * e)) @ inv)[2, 2] * n / (n - 3)
    return b[2], b[2] / sqrt(var) if var > 0 else 0.0, n


def _passes(table):
    """False-discovery limit over everything tested, then same-sign halves."""
    p = 2 * (1 - table["t"].abs().map(lambda z: 0.5 * (1 + erf(z / sqrt(2)))))
    ranked = np.sort(p.to_numpy())
    under = ranked[ranked <= FDR * np.arange(1, len(ranked) + 1) / len(ranked)]
    limit = under.max() if len(under) else -1.0
    return (p <= limit) & (table["t1"] * table["t2"] > 0)


def _test(returns, factors, market):
    half = len(returns) // 2
    rows = []
    for name in returns:
        y = returns[name]
        if y.notna().sum() < MIN_WEEKS:
            continue
        for key in factors:
            f = factors[key]
            b, t, n = sensitivity(y, f, market)
            _, t1, _ = sensitivity(y[:half], f[:half], market[:half])
            _, t2, _ = sensitivity(y[half:], f[half:], market[half:])
            rows.append((name, key, b, t, t1, t2, n))
    out = pd.DataFrame(rows, columns=["name", "factor", "b", "t", "t1", "t2", "n"])
    # A stock listed recently has no older half to check against.
    return out.dropna().reset_index(drop=True)


def find_links(weekly, factors, industry):
    """weekly: week x ticker log returns. factors: week x factor changes."""
    market = weekly.mean(axis=1)
    own = _test(weekly, factors, market)
    own["ok"] = _passes(own)

    groups = industry.reindex(weekly.columns).dropna()
    sizes = groups.value_counts()
    peers = pd.DataFrame({g: weekly[groups[groups == g].index].mean(axis=1)
                          for g in sizes[sizes >= MIN_PEERS].index}, index=weekly.index)
    shared = _test(peers, factors, market)
    shared["ok"] = _passes(shared) if len(shared) else []

    links = {(r.name, r.factor): {"basis": "stock", "peers": None, "b": r.b,
                                  "t": r.t, "n": r.n}
             for r in own[own["ok"]].itertuples(index=False)}
    own_sign = own.set_index(["name", "factor"])["b"]
    for r in shared[shared["ok"]].itertuples(index=False):
        for ticker in groups[groups == r.name].index:
            key = (ticker, r.factor)
            if key not in links and own_sign.get(key, r.b) * r.b > 0:
                links[key] = {"basis": "industry", "peers": r.name, "b": r.b,
                              "t": r.t, "n": r.n}
    return links


def update(engine):
    """Never raises: an old set of links is better than a stopped pipeline."""
    try:
        ensure_schema(engine)
        raw = {k: fetch_factor(v[1]) for k, v in FACTORS.items()}
        px = pd.read_sql(text("SELECT ticker, date, close FROM daily_stock_data "
                              "WHERE close > 0 AND date >= :s"), engine,
                         params={"s": (datetime.now() - timedelta(days=5 * 366)).date()})
        ind = pd.read_sql("SELECT ticker, industry FROM fundamentals "
                          "WHERE industry IS NOT NULL", engine).set_index("ticker")["industry"]
        px["date"] = pd.to_datetime(px["date"])
        wide = px.pivot(index="date", columns="ticker", values="close").astype(float)
        last = wide.index.max()
        # Finished weeks only, or the numbers would wobble from day to day.
        if last.weekday() != 4:
            last = last - pd.Timedelta(days=last.weekday() + 3)
        week = lambda s: s[s.index <= last].resample("W-FRI").last()
        weekly = np.log(week(wide)).diff().iloc[1:].clip(-0.3, 0.3)
        factors = pd.DataFrame({k: change(week(s), k) for k, s in raw.items()}).reindex(weekly.index)
        keep = factors.notna().all(axis=1)
        links = find_links(weekly[keep], factors[keep], ind)

        rows = [{"ticker": t, "factor": f, "basis": v["basis"], "peers": v["peers"],
                 "effect": float(v["b"] * FACTORS[f][2]), "t": float(v["t"]),
                 "n": int(v["n"]), "d": last.date()} for (t, f), v in links.items()]
        moves = [{"f": k, "d": s.index[-1].date(), "l": float(s.iloc[-1]),
                  "m": float(s.iloc[-1] - s.iloc[-6] if k in IN_POINTS
                             else s.iloc[-1] / s.iloc[-6] - 1)} for k, s in raw.items()]
        with engine.begin() as c:
            c.execute(text("DELETE FROM world_links"))
            if rows:
                c.execute(text("INSERT INTO world_links VALUES "
                               "(:ticker, :factor, :basis, :peers, :effect, :t, :n, :d)"), rows)
            c.execute(text("DELETE FROM world_moves"))
            c.execute(text("INSERT INTO world_moves VALUES (:f, :d, :l, :m)"), moves)
        record_check(engine, "world_links", len(rows), f"weeks to {last.date()}")
        counts = pd.DataFrame(rows).groupby(["factor", "basis"]).size() if rows else "none"
        print(f"[world-links] {len(rows)} links over {len({r['ticker'] for r in rows})} "
              f"stocks, weeks to {last.date()}\n{counts}")
    except Exception as e:
        print(f"[world-links] FAILED, keeping the old links: {type(e).__name__}: {str(e)[:200]}")


# --- READ --------------------------------------------------------------------

def for_ticker(conn, ticker):
    """Strongest first. Plain SQL, so the API can serve it cheaply."""
    rows = conn.execute(text("""
        SELECT l.factor, l.basis, l.peers, l.effect, l.t_stat, l.weeks,
               m.week_move, m.as_of
          FROM world_links l LEFT JOIN world_moves m ON m.factor = l.factor
         WHERE l.ticker = :t ORDER BY ABS(l.effect) DESC"""), {"t": ticker}).mappings()
    return [{"factor": r["factor"], "label": FACTORS[r["factor"]][0],
             "when": FACTORS[r["factor"]][3], "basis": r["basis"], "peers": r["peers"],
             "effect": float(r["effect"]), "weeks": int(r["weeks"]),
             "week_move": float(r["week_move"]) if r["week_move"] is not None else None,
             "in_points": r["factor"] in IN_POINTS, "as_of": str(r["as_of"])}
            for r in rows if r["factor"] in FACTORS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Measured links from world events to stocks")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--show", metavar="TICKER")
    args = ap.parse_args()
    if args.update:
        update(get_engine())
    if args.show:
        with get_engine().connect() as conn:
            for link in for_ticker(conn, args.show.upper()):
                who = f"its industry ({link['peers']})" if link["peers"] else "this stock"
                print(f"  When {link['label']} {link['when']}: {who} {link['effect']:+.1%} "
                      f"against other stocks. This week: {link['week_move']:+.1%}")
    if not (args.update or args.show):
        ap.print_help()
