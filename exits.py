"""
Exit policy engine — when to sell, expressed as rules with measurable expectancy.

Why rules and not a forecast
---------------------------
"Sell at the most profitable moment" is only identifiable in hindsight; the peak
is obvious afterwards and invisible at the time. What is buildable is a policy:
a small set of rules, each of which can be run over history and scored. You get
a number instead of an opinion, and it works even though the ranking signal is
only mildly predictive.

The rules
---------
  trailing stop    Price falls TRAIL_ATR x ATR below its highest close since
                   entry. ATR-scaled so a volatile name gets more rope than a
                   quiet one — a fixed percentage stop is really a bet on
                   volatility, not on the stock.
  hard stop        Down HARD_STOP from entry. Disaster protection.
  profit target    Up TARGET from entry.
  time stop        Held TIME_STOP bars without reaching the target. The thesis
                   had its window and did not work.
  thesis broken    The signal that justified the buy has decayed — the name has
                   fallen to decile EXIT_DECILE or below. This is the strongest
                   reason to sell, because it is the reason you bought failing,
                   not just a price move.

Tax is a modifier, not a rule
-----------------------------
Indian listed equity is taxed at 20% under 12 months and 12.5% above. A winner
sitting days away from that boundary can net more by waiting, so when an exit
fires on a profitable position close to its LTCG date, the engine says so rather
than silently overriding the rule. The decision stays yours.

CLI
---
    py -3.13 exits.py --check                  # evaluate open positions
    py -3.13 exits.py --backtest               # expectancy vs just holding
    py -3.13 exits.py --backtest --years 3
"""

import argparse
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

import portfolio as pf

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from db import get_engine, database_url  # noqa: E402

# Policy parameters. Deliberately few: every extra knob is another chance to
# overfit the backtest.
TRAIL_ATR = 3.0
HARD_STOP = 0.15
TARGET = 0.20
TIME_STOP = 60
EXIT_DECILE = 3
LTCG_WARN_DAYS = 45          # flag a near-boundary winner this far out

SEVERITY = {"EXIT": 2, "WARN": 1, "HOLD": 0}





# --- RULE EVALUATION (pure; the backtest and the live check share it) --------

def evaluate_path(entry_price, closes, highs, lows, decile=None,
                  trail_atr=TRAIL_ATR, hard_stop=HARD_STOP, target=TARGET,
                  time_stop=TIME_STOP, exit_decile=EXIT_DECILE):
    """Walk a price path from entry and return (exit_index, reason).

    exit_index is the bar on which the policy would have sold; None means the
    path ended with the position still open.
    """
    peak = entry_price
    atr = _atr(highs, lows, closes)

    for i in range(len(closes)):
        px = closes[i]
        if not np.isfinite(px):
            continue
        peak = max(peak, px)
        a = atr[i] if i < len(atr) and np.isfinite(atr[i]) else entry_price * 0.02

        if px <= entry_price * (1 - hard_stop):
            return i, "hard stop"
        if px >= entry_price * (1 + target):
            return i, "profit target"
        if px <= peak - trail_atr * a:
            return i, "trailing stop"
        if decile is not None and i > 0 and decile <= exit_decile:
            return i, "thesis broken"
        if i >= time_stop:
            return i, "time stop"
    return None, "still open"


def _atr(highs, lows, closes, length=14):
    """Average true range, computed inline so the backtest needs no extra join."""
    n = len(closes)
    tr = np.full(n, np.nan)
    for i in range(n):
        if i == 0:
            tr[i] = highs[i] - lows[i]
        else:
            tr[i] = max(highs[i] - lows[i],
                        abs(highs[i] - closes[i - 1]),
                        abs(lows[i] - closes[i - 1]))
    return pd.Series(tr).rolling(length, min_periods=3).mean().to_numpy()


# --- LIVE CHECK on real positions -------------------------------------------

def check_positions(engine):
    """Evaluate every open position against the policy, today."""
    positions = pf.get_positions(engine)["positions"]
    if not positions:
        return []

    tickers = [p["ticker"] for p in positions]
    from sqlalchemy import bindparam
    hist = pd.read_sql(
        text("SELECT ticker, date, high, low, close, atr FROM daily_stock_data "
             "WHERE ticker IN :t ORDER BY ticker, date")
        .bindparams(bindparam("t", expanding=True)),
        engine, params={"t": tickers})
    hist["date"] = pd.to_datetime(hist["date"])

    ranks = pd.read_sql(
        text("SELECT ticker, decile FROM stock_rankings WHERE horizon_days = 30 "
             "AND as_of = (SELECT MAX(as_of) FROM stock_rankings)"), engine)
    decile_by = dict(zip(ranks["ticker"], ranks["decile"]))

    out = []
    today = date.today()

    for p in positions:
        bars = hist[hist["ticker"] == p["ticker"]]
        entry = pd.to_datetime(p["oldest_buy"])
        since = bars[bars["date"] >= entry]
        if since.empty:
            continue

        closes = since["close"].astype(float).to_numpy()
        atr_col = pd.to_numeric(since["atr"], errors="coerce").to_numpy()
        entry_price = float(p["avg_cost"])
        px = float(p["last_price"] or closes[-1])
        peak = float(np.nanmax(closes))
        atr = atr_col[-1] if len(atr_col) and np.isfinite(atr_col[-1]) else px * 0.02
        decile = decile_by.get(p["ticker"])
        gain = px / entry_price - 1

        signals = []
        if px <= entry_price * (1 - HARD_STOP):
            signals.append(("EXIT", "hard stop",
                            f"down {gain*100:.1f}% from your average cost"))
        if px >= entry_price * (1 + TARGET):
            signals.append(("EXIT", "profit target",
                            f"up {gain*100:.1f}%, at or past the {TARGET*100:.0f}% target"))
        trail_level = peak - TRAIL_ATR * atr
        if px <= trail_level:
            signals.append(("EXIT", "trailing stop",
                            f"{(peak/px-1)*100:.1f}% off its peak of ₹{peak:,.2f}"))
        elif px <= peak - TRAIL_ATR * atr * 0.7:
            signals.append(("WARN", "approaching trailing stop",
                            f"stop sits at ₹{trail_level:,.2f}"))
        if decile is not None and decile <= EXIT_DECILE:
            signals.append(("EXIT", "thesis broken",
                            f"ranking has decayed to decile {decile}"))
        elif decile is not None and decile <= EXIT_DECILE + 2:
            signals.append(("WARN", "ranking weakening", f"now decile {decile}"))
        held = (today - entry.date()).days
        if held > TIME_STOP * 1.5 and gain < TARGET / 2:
            signals.append(("WARN", "time stop",
                            f"held {held} days for {gain*100:+.1f}%"))

        # Tax modifier — never overrides, only informs.
        tax_note = None
        if p["next_ltcg_date"] and gain > 0:
            days_to = (pd.to_datetime(p["next_ltcg_date"]).date() - today).days
            if 0 < days_to <= LTCG_WARN_DAYS:
                tax_note = (f"{days_to} days from long-term treatment "
                            f"({p['next_ltcg_date']}). Selling now is taxed at "
                            f"20% rather than 12.5%.")

        verdict = "HOLD"
        for sev, _, _ in signals:
            if SEVERITY[sev] > SEVERITY[verdict]:
                verdict = sev

        out.append({
            "ticker": p["ticker"], "verdict": verdict,
            "entry_price": entry_price, "last_price": px,
            "gain_pct": gain, "peak": peak,
            "trailing_stop_at": round(trail_level, 2),
            "decile": decile, "held_days": held,
            "signals": [{"severity": s, "rule": r, "detail": d} for s, r, d in signals],
            "tax_note": tax_note,
        })

    out.sort(key=lambda r: -SEVERITY[r["verdict"]])
    return out


# --- BACKTEST ----------------------------------------------------------------

VARIANTS = {
    # name: (trail_atr, hard_stop, target, time_stop)
    "stop + 20% target":   (3.0, 0.15, 0.20, 60),
    "stop, no target":     (3.0, 0.15, 9.99, 60),
    "wide trail, no tgt":  (5.0, 0.20, 9.99, 90),
    "tight trail, no tgt": (2.0, 0.15, 9.99, 60),
    "hard stop only":      (99.0, 0.15, 9.99, 90),
}


def backtest(engine, years=3, max_hold=90, top_decile=10):
    """Score the policy against simply holding.

    Entries are every date a name sits in the top decile of the signal — the
    same rule the screener uses — so this measures the policy on the trades the
    app would actually suggest.
    """
    start = date.today() - timedelta(days=365 * years + 400)   # +warmup
    print(f"Loading price panel since {start}...", flush=True)
    df = pd.read_sql(
        text("SELECT trade_date AS date, symbol, high_price AS high, "
             "low_price AS low, close_price AS close, turnover "
             "FROM nse_universe WHERE close_price > 0 AND trade_date >= :s "
             "ORDER BY symbol, trade_date"),
        engine, params={"s": start})
    df["date"] = pd.to_datetime(df["date"])
    print(f"  {len(df):,} rows, {df.symbol.nunique():,} symbols", flush=True)

    g = df.groupby("symbol", sort=False)
    # Same corporate-action neutralisation as research_pit.py.
    r = g["close"].transform(lambda s: s.pct_change()).clip(-0.35, 0.35).fillna(0)
    df["adj"] = g.apply(lambda x: (1 + r.loc[x.index]).cumprod(),
                        include_groups=False).reset_index(level=0, drop=True)
    df["mom"] = g["adj"].transform(lambda s: s.shift(21) / s.shift(252) - 1)
    df["liq"] = g["turnover"].transform(lambda s: s.rolling(21, min_periods=10).median())
    df = df.dropna(subset=["mom", "liq", "adj"])

    df["liq_rank"] = df.groupby("date")["liq"].rank(ascending=False, method="first")
    df = df[df["liq_rank"] <= 500]
    df["decile"] = df.groupby("date")["mom"].transform(
        lambda s: np.minimum((s.rank(pct=True) * 10).astype(int) + 1, 10))

    # Matrices make the forward walk cheap.
    px = df.pivot_table(index="date", columns="symbol", values="adj")
    hi = df.pivot_table(index="date", columns="symbol", values="high")
    lo = df.pivot_table(index="date", columns="symbol", values="low")
    dec = df.pivot_table(index="date", columns="symbol", values="decile")
    dates = px.index.to_numpy()

    entries = df[(df["decile"] == top_decile) & (df["date"] >= pd.Timestamp(
        date.today() - timedelta(days=365 * years)))]
    # One entry per name per month keeps trades independent rather than
    # counting the same position 20 times.
    entries = entries.assign(m=entries["date"].values.astype("datetime64[M]"))
    entries = entries.groupby(["symbol", "m"], as_index=False).first()
    print(f"  {len(entries):,} independent entry events", flush=True)

    rows = []
    date_pos = {d: i for i, d in enumerate(dates)}
    for e in entries.itertuples():
        j = e.symbol
        i0 = date_pos.get(np.datetime64(e.date))
        if i0 is None or j not in px.columns:
            continue
        end = min(i0 + max_hold + 1, len(dates))
        path = px[j].to_numpy()[i0:end]
        if len(path) < 10 or not np.isfinite(path[0]):
            continue
        entry_price = path[0]
        h = hi[j].to_numpy()[i0:end]
        l = lo[j].to_numpy()[i0:end]
        row = {
            "symbol": j, "date": e.date,
            "hold_30": path[min(30, len(path) - 1)] / entry_price - 1,
            "hold_60": path[min(60, len(path) - 1)] / entry_price - 1,
            "hold_max": path[-1] / entry_price - 1,
            "worst": np.nanmin(path) / entry_price - 1,
        }
        for vname, (ta, hs, tg, ts) in VARIANTS.items():
            idx, reason = evaluate_path(entry_price, path, h, l, decile=None,
                                        trail_atr=ta, hard_stop=hs,
                                        target=tg, time_stop=ts)
            ei = idx if idx is not None else len(path) - 1
            row[vname] = path[ei] / entry_price - 1
            row[vname + "|held"] = ei
            if vname == "stop + 20% target":
                row["reason"] = reason
                row["held"] = ei
                row["policy"] = row[vname]
        rows.append(row)

    res = pd.DataFrame(rows)
    if res.empty:
        print("No usable entries.")
        return None
    report(res, max_hold)
    return res


def report(res, max_hold):
    def block(name, col, held=None):
        r = res[col]
        print(f"  {name:<22}{r.mean()*100:>+9.2f}%{r.median()*100:>+10.2f}%"
              f"{(r > 0).mean()*100:>9.1f}%{(held if held is not None else max_hold):>9.0f}")

    print()
    print("=" * 78)
    print(f" EXIT POLICY VARIANTS vs HOLDING   |   {len(res):,} trades")
    print("=" * 78)
    print(f"  {'STRATEGY':<24}{'MEAN':>10}{'MEDIAN':>10}{'WIN RATE':>10}"
          f"{'BARS':>8}{'WORST':>10}")
    print("-" * 78)
    for vname in VARIANTS:
        if vname not in res.columns:
            continue
        r = res[vname]
        print(f"  {vname:<24}{r.mean()*100:>+9.2f}%{r.median()*100:>+9.2f}%"
              f"{(r > 0).mean()*100:>9.1f}%{res[vname+'|held'].mean():>8.0f}"
              f"{r.min()*100:>9.1f}%")
    print("  " + "." * 74)
    for label, col, held in [("hold 30 bars", "hold_30", 30),
                             ("hold 60 bars", "hold_60", 60),
                             (f"hold {max_hold} bars", "hold_max", max_hold)]:
        r = res[col]
        print(f"  {label:<24}{r.mean()*100:>+9.2f}%{r.median()*100:>+9.2f}%"
              f"{(r > 0).mean()*100:>9.1f}%{held:>8}{r.min()*100:>9.1f}%")
    print("-" * 78)

    # Context matters more than the table. hold-90 averaging +8.9% per 90 bars
    # is roughly +25%/yr of drift: this sample is a strong bull market, and in a
    # bull market almost any exit rule loses to holding by construction. The
    # case for stops is made in the drawdowns, which this period barely tests.
    ann = (1 + res["hold_max"].mean()) ** (252 / max_hold) - 1
    print(f"  MARKET REGIME: holding {max_hold} bars returned "
          f"{res['hold_max'].mean()*100:+.2f}% on average, about {ann*100:+.0f}%/yr.")
    print( "                 In a market drifting up this hard, exits lose to")
    print( "                 holding almost by construction. Read the median and")
    print( "                 win rate, not the mean.")
    print()
    edge = res["policy"].mean() - res["hold_30"].mean()
    print(f"  policy minus hold-30 : {edge*100:+.2f}%   "
          f"avg hold {res['held'].mean():.0f} bars vs 30")
    print(f"  worst drawdown seen  : policy caps at -{HARD_STOP*100:.0f}%, "
          f"holding saw {res['worst'].min()*100:.1f}%")
    print()
    print("  exits by reason:")
    for reason, grp in res.groupby("reason"):
        print(f"    {reason:<18}{len(grp):>6}  ({len(grp)/len(res)*100:>4.1f}%)  "
              f"mean {grp['policy'].mean()*100:+.2f}%  held {grp['held'].mean():.0f} bars")
    print("=" * 72)


# The repository is public, so its Actions logs and log artifacts are too.
# Nothing about what is held may be printed there, including how many.
LOGS_ARE_PUBLIC = os.environ.get("GITHUB_ACTIONS") == "true"


def _print_check(engine):
    rows = check_positions(engine)
    if LOGS_ARE_PUBLIC:
        print("Exit review ran. Results are withheld: this log is public.")
        return
    if not rows:
        print("No open positions. Record one with portfolio.py --buy.")
        return
    print()
    print("=" * 72)
    print(" EXIT REVIEW")
    print("=" * 72)
    for r in rows:
        mark = {"EXIT": "SELL", "WARN": "WATCH", "HOLD": "hold"}[r["verdict"]]
        print(f"\n  {r['ticker']:<16} {mark:<6} "
              f"₹{r['last_price']:,.2f}  ({r['gain_pct']*100:+.1f}% from cost)")
        print(f"    peak ₹{r['peak']:,.2f} | trailing stop ₹{r['trailing_stop_at']:,.2f}"
              f" | decile {r['decile']} | held {r['held_days']}d")
        for s in r["signals"]:
            print(f"      [{s['severity']}] {s['rule']}: {s['detail']}")
        if r["tax_note"]:
            print(f"      [TAX] {r['tax_note']}")
        if not r["signals"]:
            print("      nothing triggered")
    print("\n" + "=" * 72)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Exit policy engine")
    ap.add_argument("--check", action="store_true", help="review open positions")
    ap.add_argument("--backtest", action="store_true", help="measure expectancy")
    ap.add_argument("--years", type=int, default=3)
    ap.add_argument("--max-hold", type=int, default=90)
    args = ap.parse_args()

    eng = get_engine()
    if args.check:
        _print_check(eng)
    elif args.backtest:
        backtest(eng, args.years, args.max_hold)
    else:
        ap.print_help()
