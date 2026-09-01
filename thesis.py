"""
Buy thesis — the case for owning a stock, as a structured object.

Why structured and not prose
----------------------------
A paragraph is something you either trust or don't. A thesis broken into named
pillars, each carrying its own evidence, is something you can inspect, disagree
with in one place, and — crucially — MONITOR. Every thesis ships with
falsifiers: concrete, machine-checkable conditions that would prove it wrong.
Store those at the moment of the call and the exit engine has something real to
test, instead of inferring intent from a price move.

That is why 5.4 and 7.6 are the same feature: the reason you bought and the
trigger to sell are two views of one object.

Honesty about the pillars
-------------------------
Only MOMENTUM has been measured out-of-sample in this project — rank IC +0.0153
on a point-in-time universe, which is real but marginal. Valuation, quality and
growth are shown as CONTEXT, not as validated predictors, and they are weighted
and labelled accordingly. Presenting an unvalidated factor with the same
confidence as a tested one is how a dashboard starts lying quietly.

CLI
---
    py -3.13 thesis.py --ticker RELIANCE.NS
    py -3.13 thesis.py --ticker RELIANCE.NS --narrate
    py -3.13 thesis.py --check RELIANCE.NS      # have the falsifiers broken?
"""

import argparse
import json
import os
import sys
from datetime import date, datetime

import numpy as np
import pandas as pd
import requests
from sqlalchemy import create_engine, text

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

DB_URL = os.environ.get(
    "MARKET_DB_URL", "mysql+pymysql://root:admin@localhost:3306/market_data"
)

# Momentum carries most of the weight because it is the only pillar with
# out-of-sample evidence behind it. The rest inform, they do not predict.
PILLAR_WEIGHTS = {
    "momentum": 0.50,
    "valuation": 0.20,
    "quality": 0.20,
    "growth": 0.10,
}

VALIDATED = {"momentum"}


def get_engine():
    return create_engine(DB_URL)


SCHEMA = """
CREATE TABLE IF NOT EXISTS thesis (
    id             BIGINT AUTO_INCREMENT PRIMARY KEY,
    ticker         VARCHAR(32)  NOT NULL,
    as_of          DATE         NOT NULL,
    verdict        VARCHAR(16)  NOT NULL,
    score          DOUBLE       NOT NULL,
    price_at_call  DOUBLE       NULL,
    pillars        TEXT         NOT NULL,
    falsifiers     TEXT         NOT NULL,
    narrative      TEXT         NULL,
    signal_version VARCHAR(32)  NOT NULL,
    created_at     DATETIME     NOT NULL,
    UNIQUE KEY uq_thesis (ticker, as_of),
    KEY idx_ticker (ticker, as_of)
) ENGINE=InnoDB;
"""


def ensure_schema(engine):
    with engine.begin() as conn:
        conn.execute(text(SCHEMA))


# --- EVIDENCE GATHERING ------------------------------------------------------

def _fetch(engine, ticker):
    with engine.connect() as c:
        rank = c.execute(text("""
            SELECT r.rank_pos, r.universe, r.decile, r.mom_12_1, r.as_of,
                   c.mean_return, c.hit_rate
              FROM stock_rankings r
              LEFT JOIN decile_calibration c
                     ON c.horizon_days = r.horizon_days AND c.decile = r.decile
                    AND c.signal_version = r.signal_version
             WHERE r.ticker = :t AND r.horizon_days = 30
             ORDER BY r.as_of DESC LIMIT 1"""), {"t": ticker}).mappings().fetchone()

        fund = c.execute(text("SELECT * FROM fundamentals WHERE ticker = :t"),
                         {"t": ticker}).mappings().fetchone()

        px = c.execute(text("""
            SELECT close, atr, sma_50, sma_200, date FROM daily_stock_data
             WHERE ticker = :t AND close IS NOT NULL
             ORDER BY date DESC LIMIT 1"""), {"t": ticker}).mappings().fetchone()

    peers = pd.DataFrame()
    if fund and fund.get("sector"):
        peers = pd.read_sql(text("SELECT * FROM fundamentals WHERE sector = :s"),
                            engine, params={"s": fund["sector"]})
    return rank, fund, px, peers


def _pctile(peers, col, value, lower_is_better=False):
    """Share of sector peers this value beats. None when the peer set is thin."""
    if peers.empty or col not in peers.columns or value is None:
        return None
    s = pd.to_numeric(peers[col], errors="coerce").dropna()
    if len(s) < 5:
        return None
    p = float((s < float(value)).mean())
    return 1 - p if lower_is_better else p


def _num(row, key):
    if not row:
        return None
    v = row.get(key)
    return float(v) if isinstance(v, (int, float)) and np.isfinite(float(v)) else None


# --- PILLARS -----------------------------------------------------------------

def build_pillars(rank, fund, px, peers):
    pillars = {}

    # --- momentum (the only measured pillar) ---
    if rank:
        d = int(rank["decile"])
        pillars["momentum"] = {
            "score": round((d - 5.5) / 4.5, 3),
            "validated": True,
            "evidence": [
                f"Ranked #{rank['rank_pos']} of {rank['universe']} on 12-month momentum",
                f"Decile {d} of 10" + (" (strongest)" if d == 10 else ""),
                (f"12-1 momentum {rank['mom_12_1']*100:+.1f}%"
                 if rank["mom_12_1"] is not None else None),
                (f"Stocks ranked here historically returned "
                 f"{rank['mean_return']*100:+.2f}% over 30 days, positive "
                 f"{rank['hit_rate']*100:.0f}% of the time"
                 if rank["mean_return"] is not None else None),
            ],
        }

    # --- valuation ---
    ev, scores = [], []
    for col, label, fmt in [("trailing_pe", "P/E", "{:.1f}"),
                            ("price_to_book", "Price/book", "{:.2f}"),
                            ("peg_ratio", "PEG", "{:.2f}")]:
        v = _num(fund, col)
        if v is None or v <= 0:
            continue
        p = _pctile(peers, col, v, lower_is_better=True)
        if p is None:
            ev.append(f"{label} {fmt.format(v)}")
            continue
        scores.append(p * 2 - 1)
        # Phrase whichever side is true. "Cheaper than 7% of its sector" is
        # accurate and reads as praise; "more expensive than 93%" is the same
        # fact stated so it cannot be misread — by a person or by the model.
        ev.append(f"{label} {fmt.format(v)} — cheaper than {p*100:.0f}% of its sector"
                  if p >= 0.5 else
                  f"{label} {fmt.format(v)} — more expensive than {(1-p)*100:.0f}% of its sector")
    if ev:
        pillars["valuation"] = {
            "score": round(float(np.mean(scores)), 3) if scores else 0.0,
            "validated": False, "evidence": ev,
        }

    # --- quality ---
    ev, scores = [], []
    for col, label, lower_better, pctfmt in [
            ("return_on_equity", "Return on equity", False, True),
            ("profit_margin", "Net margin", False, True),
            ("operating_margin", "Operating margin", False, True),
            ("debt_to_equity", "Debt/equity", True, False)]:
        v = _num(fund, col)
        if v is None:
            continue
        p = _pctile(peers, col, v, lower_is_better=lower_better)
        shown = f"{v*100:.1f}%" if pctfmt else f"{v:.1f}"
        if p is None:
            ev.append(f"{label} {shown}")
            continue
        scores.append(p * 2 - 1)
        if p >= 0.5:
            phrase = ("lower than" if lower_better else "better than") + f" {p*100:.0f}%"
        else:
            phrase = ("higher than" if lower_better else "worse than") + f" {(1-p)*100:.0f}%"
        ev.append(f"{label} {shown} — {phrase} of its sector")
    if ev:
        pillars["quality"] = {
            "score": round(float(np.mean(scores)), 3) if scores else 0.0,
            "validated": False, "evidence": ev,
        }

    # --- growth ---
    ev, scores = [], []
    for col, label in [("revenue_growth", "Revenue growth"),
                       ("earnings_growth", "Earnings growth")]:
        v = _num(fund, col)
        if v is None:
            continue
        p = _pctile(peers, col, v)
        if p is None:
            ev.append(f"{label} {v*100:+.1f}%")
            continue
        scores.append(p * 2 - 1)
        ev.append(f"{label} {v*100:+.1f}% — ahead of {p*100:.0f}% of its sector"
                  if p >= 0.5 else
                  f"{label} {v*100:+.1f}% — behind {(1-p)*100:.0f}% of its sector")
    if ev:
        pillars["growth"] = {
            "score": round(float(np.mean(scores)), 3) if scores else 0.0,
            "validated": False, "evidence": ev,
        }

    # --- risk (never scored as a reason to buy; it is a caution) ---
    ev = []
    hi, lo = _num(fund, "week52_high"), _num(fund, "week52_low")
    close = _num(px, "close")
    if close and hi:
        ev.append(f"{(1 - close/hi)*100:.0f}% below its 52-week high of ₹{hi:,.0f}")
    if close and lo:
        ev.append(f"{(close/lo - 1)*100:.0f}% above its 52-week low of ₹{lo:,.0f}")
    atr = _num(px, "atr")
    if atr and close:
        ev.append(f"Typical daily range {atr/close*100:.1f}% of price")
    b = _num(fund, "beta")
    if b is not None:
        ev.append(f"Beta {b:.2f} — {'more' if b > 1 else 'less'} volatile than the market")
    if ev:
        pillars["risk"] = {"score": None, "validated": False, "evidence": ev}

    for p in pillars.values():
        p["evidence"] = [e for e in p["evidence"] if e]
    return pillars


# --- FALSIFIERS --------------------------------------------------------------

def build_falsifiers(ticker, rank, fund, px):
    """Concrete, checkable conditions that would break the case.

    Each carries the machine-readable comparison the monitor uses, so this is
    not a prose promise — it is something the exit engine can evaluate daily.
    """
    out = []
    close = _num(px, "close")
    atr = _num(px, "atr")

    if close and atr:
        level = round(close - 3.0 * atr, 2)
        out.append({
            "kind": "price_below", "threshold": level,
            "text": f"Price closes below ₹{level:,.2f} (3x its typical daily range "
                    f"beneath today's ₹{close:,.2f})",
        })
    if rank:
        out.append({
            "kind": "decile_below", "threshold": 3,
            "text": "Momentum ranking decays to decile 3 or below — the reason "
                    "for owning it stops being true",
        })
    rg = _num(fund, "revenue_growth")
    if rg is not None and rg > 0:
        out.append({
            "kind": "revenue_growth_below", "threshold": 0.0,
            "text": f"Revenue growth turns negative (currently {rg*100:+.1f}%)",
        })
    de = _num(fund, "debt_to_equity")
    if de is not None:
        cap = round(de * 1.5, 1)
        out.append({
            "kind": "debt_to_equity_above", "threshold": cap,
            "text": f"Debt/equity rises above {cap:.1f} (currently {de:.1f})",
        })
    if close:
        out.append({
            "kind": "drawdown_below", "threshold": round(close * 0.85, 2),
            "text": f"Price falls 15% to ₹{close*0.85:,.2f} without a change in the story",
        })
    return out


# --- ASSEMBLY ----------------------------------------------------------------

def build_thesis(engine, ticker):
    ticker = ticker.upper()
    rank, fund, px, peers = _fetch(engine, ticker)
    if not rank and not fund:
        return None

    pillars = build_pillars(rank, fund, px, peers)
    scored = {k: v for k, v in pillars.items() if v["score"] is not None}
    if scored:
        wsum = sum(PILLAR_WEIGHTS.get(k, 0.1) for k in scored)
        score = sum(v["score"] * PILLAR_WEIGHTS.get(k, 0.1)
                    for k, v in scored.items()) / (wsum or 1)
    else:
        score = 0.0

    verdict = ("strong" if score >= 0.35 else
               "constructive" if score >= 0.12 else
               "mixed" if score >= -0.12 else "weak")

    return {
        "ticker": ticker,
        "as_of": (rank["as_of"] if rank else date.today()),
        "score": round(float(score), 3),
        "verdict": verdict,
        "price_at_call": _num(px, "close"),
        "sector": (fund or {}).get("sector"),
        "peer_count": int(len(peers)),
        "pillars": pillars,
        "falsifiers": build_falsifiers(ticker, rank, fund, px),
        "caveat": ("Only the momentum pillar has been tested out of sample "
                   "(rank IC +0.0153, marginal). Valuation, quality and growth "
                   "are context, not validated predictors."),
    }


def store(engine, th, narrative=None):
    ensure_schema(engine)
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO thesis (ticker, as_of, verdict, score, price_at_call,
                                pillars, falsifiers, narrative, signal_version, created_at)
            VALUES (:ticker, :as_of, :verdict, :score, :price_at_call,
                    :pillars, :falsifiers, :narrative, :sv, :created_at)
            ON DUPLICATE KEY UPDATE
                verdict=VALUES(verdict), score=VALUES(score),
                price_at_call=VALUES(price_at_call), pillars=VALUES(pillars),
                falsifiers=VALUES(falsifiers),
                narrative=COALESCE(VALUES(narrative), narrative),
                created_at=VALUES(created_at)
        """), {
            "ticker": th["ticker"], "as_of": th["as_of"], "verdict": th["verdict"],
            "score": th["score"], "price_at_call": th["price_at_call"],
            "pillars": json.dumps(th["pillars"]),
            "falsifiers": json.dumps(th["falsifiers"]),
            "narrative": narrative, "sv": "momentum-v1",
            "created_at": datetime.now(),
        })


# --- MONITORING: have the falsifiers broken? --------------------------------

def check_falsifiers(engine, ticker, as_of=None):
    """Test a stored thesis against today. This is what closes the loop."""
    ticker = ticker.upper()
    with engine.connect() as c:
        sql = ("SELECT as_of, falsifiers, price_at_call FROM thesis "
               "WHERE ticker = :t")
        params = {"t": ticker}
        if as_of:
            sql += " AND as_of = :d"; params["d"] = as_of
        sql += " ORDER BY as_of DESC LIMIT 1"
        row = c.execute(text(sql), params).mappings().fetchone()
        if not row:
            return None

        px = c.execute(text("SELECT close FROM daily_stock_data WHERE ticker=:t "
                            "AND close IS NOT NULL ORDER BY date DESC LIMIT 1"),
                       {"t": ticker}).scalar()
        dec = c.execute(text("SELECT decile FROM stock_rankings WHERE ticker=:t "
                             "AND horizon_days=30 ORDER BY as_of DESC LIMIT 1"),
                        {"t": ticker}).scalar()
        fund = c.execute(text("SELECT revenue_growth, debt_to_equity FROM "
                              "fundamentals WHERE ticker=:t"),
                         {"t": ticker}).mappings().fetchone()

    results = []
    for f in json.loads(row["falsifiers"]):
        kind, thr = f["kind"], f["threshold"]
        actual, broken = None, False
        if kind in ("price_below", "drawdown_below") and px is not None:
            actual, broken = float(px), float(px) < thr
        elif kind == "decile_below" and dec is not None:
            actual, broken = int(dec), int(dec) <= thr
        elif kind == "revenue_growth_below" and fund and fund["revenue_growth"] is not None:
            actual, broken = float(fund["revenue_growth"]), float(fund["revenue_growth"]) < thr
        elif kind == "debt_to_equity_above" and fund and fund["debt_to_equity"] is not None:
            actual, broken = float(fund["debt_to_equity"]), float(fund["debt_to_equity"]) > thr
        results.append({**f, "actual": actual, "broken": broken})

    return {"ticker": ticker, "as_of": str(row["as_of"]),
            "price_at_call": row["price_at_call"], "price_now": float(px) if px else None,
            "checks": results, "broken_count": sum(1 for r in results if r["broken"])}


# --- NARRATIVE ---------------------------------------------------------------

def narrate(th, timeout=45):
    """Ask the local model to explain the STRUCTURED thesis.

    The old prompt handed over raw indicator values and let the model invent a
    story around them. Giving it the assembled pillars means it explains real
    reasoning instead of generating plausible text around noise.
    """
    lines = []
    for name, p in th["pillars"].items():
        tag = "measured" if p.get("validated") else "context only"
        sc = "n/a" if p["score"] is None else f"{p['score']:+.2f}"
        lines.append(f"{name.upper()} (score {sc}, {tag}):")
        lines += [f"  - {e}" for e in p["evidence"]]

    prompt = f"""You are explaining an investment case to someone who is smart but not a finance professional.

Stock: {th['ticker']}  Sector: {th.get('sector') or 'unknown'}
Overall verdict: {th['verdict']} (score {th['score']:+.2f} from -1 to +1)

THE EVIDENCE:
{chr(10).join(lines)}

WHAT WOULD PROVE THIS WRONG:
{chr(10).join('  - ' + f['text'] for f in th['falsifiers'])}

IMPORTANT: {th['caveat']}

Write 4-5 sentences in plain English. Say what the case rests on, name the single
biggest weakness honestly, and mention that only the momentum evidence has been
tested.

Rules:
- Read the comparisons exactly as written. "More expensive than 93% of its
  sector" means expensive, not reasonable. Never reverse the direction.
- Do not invent facts beyond the evidence above.
- Do not give advice or tell the reader what to do."""

    try:
        r = requests.post("http://localhost:11434/api/generate",
                          json={"model": "qwen2.5-coder", "prompt": prompt,
                                "stream": False}, timeout=timeout)
        return r.json()["response"].strip()
    except Exception as e:
        return f"(Narrative unavailable: {e})"


# --- CLI ---------------------------------------------------------------------

def _print(th):
    print()
    print("=" * 72)
    print(f" BUY THESIS — {th['ticker']}   [{th['verdict'].upper()}  {th['score']:+.2f}]")
    print("=" * 72)
    if th.get("sector"):
        print(f"  {th['sector']}  ·  {th['peer_count']} sector peers  ·  as of {th['as_of']}")
    for name, p in th["pillars"].items():
        sc = "  —  " if p["score"] is None else f"{p['score']:+.2f}"
        tag = "" if p.get("validated") else "   (context only)"
        print(f"\n  {name.upper():<12} {sc}{tag}")
        for e in p["evidence"]:
            print(f"     · {e}")
    print("\n  WHAT WOULD PROVE THIS WRONG")
    for f in th["falsifiers"]:
        print(f"     · {f['text']}")
    print(f"\n  {th['caveat']}")
    print("=" * 72)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Structured buy thesis")
    ap.add_argument("--ticker", type=str)
    ap.add_argument("--narrate", action="store_true", help="add the LLM summary")
    ap.add_argument("--check", type=str, metavar="TICKER",
                    help="test a stored thesis against today")
    ap.add_argument("--top", type=int, help="build and store for the top N ranked")
    args = ap.parse_args()

    eng = get_engine()

    if args.check:
        res = check_falsifiers(eng, args.check)
        if not res:
            print(f"No stored thesis for {args.check}.")
        else:
            print(f"\n  {res['ticker']} — thesis of {res['as_of']}")
            print(f"  ₹{res['price_at_call']:,.2f} at the call, ₹{res['price_now']:,.2f} now")
            print(f"  {res['broken_count']} of {len(res['checks'])} falsifiers broken\n")
            for c in res["checks"]:
                mark = "BROKEN" if c["broken"] else "  ok  "
                print(f"   [{mark}] {c['text']}")
                if c["actual"] is not None:
                    print(f"            currently {c['actual']}")
            print()
    elif args.ticker:
        th = build_thesis(eng, args.ticker)
        if not th:
            print(f"No data for {args.ticker}.")
            sys.exit(1)
        _print(th)
        text_ = None
        if args.narrate:
            print("\n  Asking the local model...\n")
            text_ = narrate(th)
            print("  " + text_.replace("\n", "\n  "))
        store(eng, th, text_)
        print(f"\n  stored.\n")
    elif args.top:
        ensure_schema(eng)
        with eng.connect() as c:
            rows = [r[0] for r in c.execute(text(
                "SELECT ticker FROM stock_rankings WHERE horizon_days=30 "
                "AND as_of=(SELECT MAX(as_of) FROM stock_rankings) "
                "ORDER BY rank_pos LIMIT :n"), {"n": args.top}).fetchall()]
        n = 0
        for t in rows:
            th = build_thesis(eng, t)
            if th:
                store(eng, th)
                n += 1
        print(f"[thesis] built and stored {n} theses.")
    else:
        ap.print_help()
