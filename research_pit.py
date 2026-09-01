"""
Point-in-time re-measurement: does the momentum edge survive an honest universe?

The question
------------
research.py measured 12-1 momentum at rank IC +0.0344 with a +2.14% decile
spread over 30 bars. That was computed on `daily_stock_data`, which holds only
the 503 names in TODAY'S NIFTY 500. Taking the 500 most-traded NSE stocks on a
past date and asking how many are in that registry gives 56.2% for Sep 2021,
rising monotonically to 71.8% by Sep 2025 — the signature of survivorship.

Nearly half the liquid universe of 2021 is missing from that measurement, and
momentum is the factor survivorship flatters most: names that kept rising are
exactly the ones that stayed in the index.

The test
--------
Rebuild the same signal on `nse_universe` — NSE's daily bhavcopy, every security
that actually traded that day, including the ones that later delisted, merged or
fell out of the index. Select the universe point-in-time by liquidity, so the
membership decision on each date uses only what was knowable on that date.

If the edge holds, the ranking the app serves is real. If it collapses, we found
out before building anything else on top of it.

CLI
---
    py -3.13 research_pit.py --horizon 30
    py -3.13 research_pit.py --horizon 30 --top-n 500 --folds 5
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from research import evaluate, walk_forward_folds, MIN_NAMES_PER_DATE

warnings.filterwarnings("ignore")
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

DB_URL = os.environ.get(
    "MARKET_DB_URL", "mysql+pymysql://root:admin@localhost:3306/market_data"
)


def get_engine():
    return create_engine(DB_URL)


def load_pit_panel(engine):
    print("Loading point-in-time panel from nse_universe...", flush=True)
    df = pd.read_sql(
        "SELECT trade_date AS date, symbol, close_price AS close, "
        "volume, turnover FROM nse_universe WHERE close_price > 0 "
        "ORDER BY symbol, trade_date", engine)
    df["date"] = pd.to_datetime(df["date"])
    print(f"  {len(df):,} rows, {df.symbol.nunique():,} symbols, "
          f"{df.date.nunique():,} dates", flush=True)
    return df


def desplit(df, limit=0.35):
    """Rebuild prices from clipped daily returns to neutralise corporate actions.

    Neither Yahoo's quote close nor NSE's bhavcopy is split-adjusted, and
    PREV_CLOSE does not absorb them either — VEDL's demerger passes straight
    through as -64.9%. Rather than chase a corporate-actions feed, clip any
    single-day move beyond +/-limit (a real one is vanishingly rare in liquid
    names) and chain the survivors into a synthetic adjusted series. Splits stop
    poisoning both the momentum input and the forward target.
    """
    g = df.groupby("symbol", sort=False)
    r = g["close"].transform(lambda s: s.pct_change())
    n_clipped = int((r.abs() > limit).sum())
    df["ret"] = r.clip(-limit, limit).fillna(0.0)
    df["close"] = g["ret"].transform(lambda s: (1.0 + s).cumprod())
    print(f"  neutralised {n_clipped:,} single-day moves beyond "
          f"+/-{limit:.0%} (corporate actions)", flush=True)
    return df


def build(df, horizon, top_n, clean=True):
    """Features on the full panel, then a point-in-time liquidity screen.

    Liquidity is ranked on a trailing median, never on the current bar, so
    membership on date D depends only on information available at D.
    """
    print("Building features on the full traded universe...", flush=True)
    df = df.sort_values(["symbol", "date"]).copy()
    if clean:
        df = desplit(df)
    g = df.groupby("symbol", sort=False)

    df["mom_12_1"] = g["close"].transform(lambda s: s.shift(21) / s.shift(252) - 1)
    df["rev_1w"] = g["close"].transform(lambda s: s / s.shift(5) - 1)
    df["fwd_return"] = g["close"].transform(lambda s: s.shift(-horizon) / s - 1)
    # Trailing liquidity: the 21-day median turnover up to and including today.
    df["liq"] = g["turnover"].transform(lambda s: s.rolling(21, min_periods=10).median())

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["mom_12_1", "rev_1w", "fwd_return", "liq"])

    print(f"Applying point-in-time top-{top_n} liquidity screen...", flush=True)
    df["liq_rank"] = df.groupby("date")["liq"].rank(ascending=False, method="first")
    df = df[df["liq_rank"] <= top_n].copy()

    counts = df.groupby("date")["symbol"].transform("size")
    df = df[counts >= MIN_NAMES_PER_DATE].copy()

    gd = df.groupby("date", sort=False)
    df["z_mom_12_1"] = gd["mom_12_1"].rank(pct=True)
    df["z_rev_1w"] = gd["rev_1w"].rank(pct=True)
    df["y_rank"] = gd["fwd_return"].rank(pct=True)

    print(f"  {len(df):,} rows over {df.date.nunique():,} dates "
          f"({df.symbol.nunique():,} distinct names)", flush=True)
    return df


def signals(test):
    mom = test["z_mom_12_1"]
    rev = 1 - test["z_rev_1w"]
    return {
        "constant (no skill)": pd.Series(0.5, index=test.index),
        "12-1 momentum": mom,
        "1-week reversal": rev,
        "momentum + 1w reversal": (mom + rev) / 2,
        "momentum x2 + 1w rev": (2 * mom + rev) / 3,
    }


def run(horizon=30, top_n=500, n_folds=5, clean=True):
    engine = get_engine()
    data = build(load_pit_panel(engine), horizon, top_n, clean)

    folds = walk_forward_folds(data["date"].unique(), horizon, n_folds)
    if not folds:
        print("Not enough history for the requested folds.")
        return
    print(f"\nPurged walk-forward: {len(folds)} folds, {horizon}-bar purge gap\n",
          flush=True)

    results = {}
    for i, (tr, te) in enumerate(folds, 1):
        test = data[data["date"].isin(te)].copy()
        if test.empty:
            continue
        print(f"  fold {i}: test {len(test):>7,} rows from {te[0].date()}", flush=True)
        for name, score in signals(test).items():
            test["_s"] = score
            results.setdefault(name, []).append(evaluate(test, "_s"))

    print()
    print("=" * 78)
    tag = "split-neutralised" if clean else "raw prices"
    print(f" POINT-IN-TIME UNIVERSE  |  {horizon}-bar  |  top-{top_n} liquid  |  {tag}")
    print("=" * 78)
    print(f"{'SIGNAL':<30}{'RANK IC':>10}{'IC-IR':>8}{'IC>0':>8}{'SPREAD':>10}{'TOP HIT':>10}")
    print("-" * 78)
    rows = []
    for name, folds_r in results.items():
        d = pd.DataFrame(folds_r)
        rows.append((name, d["rank_ic"].mean(), d["ic_ir"].mean(),
                     d["ic_pos_rate"].mean(), d["decile_spread"].mean(),
                     d["top_decile_hit"].mean()))
    for name, ic, ir, pos, sp, hit in sorted(rows, key=lambda r: -r[1]):
        print(f"{name:<30}{ic:>+10.4f}{ir:>+8.2f}{pos*100:>7.0f}%"
              f"{sp*100:>+9.2f}%{hit*100:>9.1f}%")
    print("-" * 78)
    print(" Compare against the survivors-only run in research.py.")
    print("=" * 78)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Point-in-time survivorship-free research")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--top-n", type=int, default=500,
                    help="universe size, ranked by trailing median turnover")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--raw", action="store_true",
                    help="skip split neutralisation")
    args = ap.parse_args()
    run(args.horizon, args.top_n, args.folds, clean=not args.raw)
