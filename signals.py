"""
Production ranking signal.

What this replaces and why
--------------------------
research.py evaluated every candidate under purged walk-forward CV. The result
was unambiguous: a one-line momentum calculation beats the XGBoost pipeline at
both horizons, on every metric. The model even has 12-1 momentum in its feature
set and still dilutes it with noise.

    30-bar horizon      rank IC    IC-IR   IC>0    decile spread
    12-1 momentum       +0.0344    +0.38    66%       +2.14%
    XGB on rank         +0.0117    +0.03    52%       +1.15%
    XGB on raw return   +0.0056    -0.01    53%       +1.94%   <- old app

    Re-measured 2026-09-01 on a POINT-IN-TIME universe (research_pit.py):
    the daily NSE bhavcopy, top 500 by trailing liquidity, split-neutralised,
    which includes the names that later delisted or left the index.

    30-bar              rank IC    IC-IR   IC>0    decile spread
    survivors only      +0.0344    +0.38    66%       +2.14%
    point-in-time       +0.0153    +0.20    55%       +1.21%

    About half the apparent edge was survivorship. What remains is real but
    marginal: IC +0.0153 sits BELOW the +0.02 threshold worth trusting, and the
    signal orders correctly on only 55% of dates. The +1.21% spread still clears
    round-trip costs, so this is worth serving — with its live scorecard beside
    it — but not worth believing hard.

    At 7 bars the momentum + 1-week-reversal blend holds up best
    (IC +0.0243, spread +0.42%), which is why SIGNAL_SPEC keeps the blend there.

So the production signal is a factor composite, not a learned model. No
training, no retraining, no hyperparameters, no drift, and it is explainable in
one sentence to the person reading the dashboard.

    7-bar  : (12-1 momentum + 1-week reversal) / 2     IC +0.0296, IR +0.31
    30-bar : 12-1 momentum                             IC +0.0344, IR +0.38

Turning a rank into the 7d/30d number the dashboard shows
---------------------------------------------------------
A rank is not a forecast. Rather than fabricate a point estimate, we calibrate:
for each decile we measure what stocks ranked there have ACTUALLY returned over
the horizon, historically. A stock in decile 10 is reported as "stocks ranked
here returned +X% on average, positive Y% of the time" — an empirical
distribution, not an invented number.

CLI
---
    py -3.13 signals.py --rank              # compute + store today's rankings
    py -3.13 signals.py --calibrate         # rebuild decile calibration
    py -3.13 signals.py --top 20            # show the current shortlist
"""

import argparse
import os
import sys
from datetime import datetime

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

import prediction_log as plog
from research import build_features, load_panel, MIN_NAMES_PER_DATE

DB_URL = os.environ.get(
    "MARKET_DB_URL", "mysql+pymysql://root:admin@localhost:3306/market_data"
)

MODEL_VERSION = "momentum-v1"

# Chosen by out-of-sample CV in research.py. Weights are on percentile ranks,
# so they are unitless and need no fitting.
SIGNAL_SPEC = {
    7:  {"mom_12_1": 0.5, "rev_1w": -0.5},
    30: {"mom_12_1": 1.0},
}

N_DECILES = 10


def get_engine():
    return create_engine(DB_URL)


SCHEMA = """
CREATE TABLE IF NOT EXISTS stock_rankings (
    id           BIGINT AUTO_INCREMENT PRIMARY KEY,
    as_of        DATE          NOT NULL,
    ticker       VARCHAR(32)   NOT NULL,
    horizon_days SMALLINT      NOT NULL,
    score        DOUBLE        NOT NULL,
    rank_pos     INT           NOT NULL,
    universe     INT           NOT NULL,
    decile       TINYINT       NOT NULL,
    mom_12_1     DOUBLE        NULL,
    rev_1w       DOUBLE        NULL,
    signal_version VARCHAR(32) NOT NULL,
    created_at   DATETIME      NOT NULL,
    UNIQUE KEY uq_rank (as_of, ticker, horizon_days),
    KEY idx_asof (as_of, horizon_days, rank_pos)
) ENGINE=InnoDB;
"""

CALIB_SCHEMA = """
CREATE TABLE IF NOT EXISTS decile_calibration (
    horizon_days SMALLINT     NOT NULL,
    decile       TINYINT      NOT NULL,
    n_obs        INT          NOT NULL,
    mean_return  DOUBLE       NOT NULL,
    median_return DOUBLE      NOT NULL,
    hit_rate     DOUBLE       NOT NULL,
    p25_return   DOUBLE       NOT NULL,
    p75_return   DOUBLE       NOT NULL,
    signal_version VARCHAR(32) NOT NULL,
    updated_at   DATETIME     NOT NULL,
    PRIMARY KEY (horizon_days, decile, signal_version)
) ENGINE=InnoDB;
"""


def ensure_schema(engine):
    with engine.begin() as conn:
        conn.execute(text(SCHEMA))
        conn.execute(text(CALIB_SCHEMA))


# --- SCORING -----------------------------------------------------------------

def score_panel(df, horizon):
    """Percentile-rank the components within each date, then combine.

    Ranking within the date is what makes the weights meaningful: every
    component is on the same 0-1 scale regardless of its natural units.
    """
    spec = SIGNAL_SPEC[horizon]
    needed = list(spec)

    df = df.dropna(subset=needed).copy()
    counts = df.groupby("date")["ticker"].transform("size")
    df = df[counts >= MIN_NAMES_PER_DATE].copy()
    if df.empty:
        return df

    gd = df.groupby("date", sort=False)
    score = 0.0
    for col, weight in spec.items():
        pct = gd[col].rank(pct=True)
        # A negative weight means "low values are good" (reversal).
        score = score + (weight * pct if weight > 0 else abs(weight) * (1 - pct))
    df["score"] = score

    gs = df.groupby("date", sort=False)["score"]
    df["score_pct"] = gs.rank(pct=True)
    df["rank_pos"] = gs.rank(ascending=False, method="first").astype(int)
    df["universe"] = df.groupby("date")["ticker"].transform("size")
    # Decile 10 = most attractive.
    df["decile"] = np.minimum((df["score_pct"] * N_DECILES).astype(int) + 1, N_DECILES)
    return df


# --- CALIBRATION -------------------------------------------------------------

def calibrate(engine, horizons=(7, 30)):
    """Measure what each decile has actually returned, historically."""
    panel = load_panel(engine)
    rows = []

    for h in horizons:
        feat = build_features(panel, h)
        scored = score_panel(feat, h)
        scored = scored.dropna(subset=["fwd_return"])       # matured only
        if scored.empty:
            continue

        print(f"\n  {h}-bar calibration over {len(scored):,} matured observations")
        print(f"    {'DECILE':>7}{'N':>9}{'MEAN':>10}{'MEDIAN':>10}{'HIT':>8}")
        for d, g in scored.groupby("decile"):
            r = g["fwd_return"]
            rows.append({
                "horizon_days": h, "decile": int(d), "n_obs": len(r),
                "mean_return": float(r.mean()), "median_return": float(r.median()),
                "hit_rate": float((r > 0).mean()),
                "p25_return": float(r.quantile(0.25)),
                "p75_return": float(r.quantile(0.75)),
                "signal_version": MODEL_VERSION,
                "updated_at": datetime.now(),
            })
            print(f"    {int(d):>7}{len(r):>9,}{r.mean()*100:>+9.2f}%"
                  f"{r.median()*100:>+9.2f}%{(r>0).mean()*100:>7.1f}%")

    if rows:
        with engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO decile_calibration
                    (horizon_days, decile, n_obs, mean_return, median_return,
                     hit_rate, p25_return, p75_return, signal_version, updated_at)
                VALUES (:horizon_days, :decile, :n_obs, :mean_return, :median_return,
                        :hit_rate, :p25_return, :p75_return, :signal_version, :updated_at)
                ON DUPLICATE KEY UPDATE
                    n_obs=VALUES(n_obs), mean_return=VALUES(mean_return),
                    median_return=VALUES(median_return), hit_rate=VALUES(hit_rate),
                    p25_return=VALUES(p25_return), p75_return=VALUES(p75_return),
                    updated_at=VALUES(updated_at)
            """), rows)
    return rows


def load_calibration(engine):
    df = pd.read_sql(
        text("SELECT * FROM decile_calibration WHERE signal_version = :v"),
        engine, params={"v": MODEL_VERSION})
    return {(int(r.horizon_days), int(r.decile)): r for r in df.itertuples()}


# --- RANKING -----------------------------------------------------------------

def rank_universe(engine, horizons=(7, 30), log_predictions=True):
    """Score every stock as of the latest bar and store the ranking."""
    ensure_schema(engine)
    panel = load_panel(engine)
    calib = load_calibration(engine)
    all_rows, audit = [], []

    for h in horizons:
        feat = build_features(panel, h)
        scored = score_panel(feat, h)
        if scored.empty:
            print(f"  {h}-bar: no scorable rows")
            continue

        # Rank on the most recent date with a usable cross-section, not blindly
        # on max(date). A partial day — Yahoo settling late, an ingest cut short
        # — would otherwise either produce a ranking over a third of the market
        # or freeze the app entirely. Falling back one session is far better
        # than either.
        counts = scored.groupby("date")["ticker"].size().sort_index()
        healthy = counts.max() * 0.80
        usable = counts[counts >= healthy]
        as_of = usable.index.max() if len(usable) else counts.index.max()

        latest = scored[scored["date"] == as_of].copy()
        newest = counts.index.max()
        if as_of != newest:
            print(f"  {h}-bar: {newest.date()} has only {counts[newest]} names "
                  f"(need {healthy:.0f}); falling back to {as_of.date()}")
        print(f"  {h}-bar: ranked {len(latest)} names as of {as_of.date()}")

        for r in latest.itertuples():
            all_rows.append({
                "as_of": as_of.date(), "ticker": r.ticker, "horizon_days": h,
                "score": float(r.score_pct), "rank_pos": int(r.rank_pos),
                "universe": int(r.universe), "decile": int(r.decile),
                "mom_12_1": None if pd.isna(r.mom_12_1) else float(r.mom_12_1),
                "rev_1w": None if pd.isna(r.rev_1w) else float(r.rev_1w),
                "signal_version": MODEL_VERSION, "created_at": datetime.now(),
            })
            c = calib.get((h, int(r.decile)))
            if log_predictions and c is not None:
                audit.append({
                    "ticker": r.ticker, "made_on": as_of, "horizon_days": h,
                    "predicted_return": float(c.mean_return),
                    "price_at_prediction": float(r.close),
                })

    if all_rows:
        with engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO stock_rankings
                    (as_of, ticker, horizon_days, score, rank_pos, universe,
                     decile, mom_12_1, rev_1w, signal_version, created_at)
                VALUES (:as_of, :ticker, :horizon_days, :score, :rank_pos, :universe,
                        :decile, :mom_12_1, :rev_1w, :signal_version, :created_at)
                ON DUPLICATE KEY UPDATE
                    score=VALUES(score), rank_pos=VALUES(rank_pos),
                    universe=VALUES(universe), decile=VALUES(decile),
                    mom_12_1=VALUES(mom_12_1), rev_1w=VALUES(rev_1w),
                    created_at=VALUES(created_at)
            """), all_rows)
        print(f"  stored {len(all_rows)} ranking rows")

    # Log to the same accountability table as the old model, under a distinct
    # version, so the live scorecard compares them head to head.
    if audit:
        plog.ensure_schema(engine)
        n = plog.log_predictions(engine, audit, MODEL_VERSION)
        print(f"  logged {n} calibrated predictions as '{MODEL_VERSION}'")

    return all_rows


def top_picks(engine, horizon=30, limit=20):
    q = text("""
        SELECT r.rank_pos, r.ticker, t.company_name, t.sector, r.decile,
               r.score, r.universe, c.mean_return, c.hit_rate, c.median_return
          FROM stock_rankings r
          LEFT JOIN ticker_registry t ON t.ticker = r.ticker
          LEFT JOIN decile_calibration c
                 ON c.horizon_days = r.horizon_days AND c.decile = r.decile
                AND c.signal_version = r.signal_version
         WHERE r.horizon_days = :h
           AND r.as_of = (SELECT MAX(as_of) FROM stock_rankings WHERE horizon_days = :h)
         ORDER BY r.rank_pos ASC LIMIT :lim
    """)
    with engine.connect() as conn:
        return [dict(r) for r in
                conn.execute(q, {"h": horizon, "lim": limit}).mappings().fetchall()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Production ranking signal")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--rank", action="store_true")
    p.add_argument("--top", type=int, metavar="N")
    p.add_argument("--horizon", type=int, default=30)
    args = p.parse_args()

    eng = get_engine()
    ensure_schema(eng)

    if args.calibrate:
        print("Calibrating deciles against realised returns...")
        calibrate(eng)

    if args.rank:
        print("Ranking universe...")
        rank_universe(eng)

    if args.top:
        rows = top_picks(eng, args.horizon, args.top)
        if not rows:
            print("No rankings yet. Run --calibrate then --rank.")
        else:
            print(f"\n TOP {len(rows)} — {args.horizon}-bar horizon "
                  f"(of {rows[0]['universe']} names)")
            print(f"{'#':>4}  {'TICKER':<16}{'SECTOR':<26}{'DEC':>4}"
                  f"{'HIST RET':>10}{'HIT':>7}")
            print("-" * 74)
            for r in rows:
                mr = f"{r['mean_return']*100:+.2f}%" if r['mean_return'] is not None else "-"
                hr = f"{r['hit_rate']*100:.0f}%" if r['hit_rate'] is not None else "-"
                print(f"{r['rank_pos']:>4}  {r['ticker']:<16}"
                      f"{(r['sector'] or '')[:24]:<26}{r['decile']:>4}{mr:>10}{hr:>7}")
            print("\n HIST RET = what stocks in this decile actually returned,"
                  " historically. Not a forecast for this stock.")

    if not any([args.calibrate, args.rank, args.top]):
        p.print_help()
