"""
Research harness: purged walk-forward evaluation of ranking signals.

This module answers one question honestly: does any signal here order stocks
better than chance, out of sample?

Three things make it different from train.py
--------------------------------------------
1. CROSS-SECTIONAL TARGET. We predict where a stock lands among its peers on a
   given day, not its raw return. Ranking is a far more stable problem, and it
   is what "which should I buy" actually needs.

2. PURGED WALK-FORWARD CV. A 7-bar forward target overlaps the next 7 rows, so
   a naive split leaks the answer across the fold boundary. We purge a gap of
   exactly `horizon` bars between train and test.

3. BASELINES. A model is only interesting if it beats 12-1 momentum. Most
   published equity ML does not. We check that first, cheaply.

A note on macro features
------------------------
nifty_trend and usd_trend are identical for every stock on a given date. In a
cross-sectional ranking model they carry exactly zero information — after
per-date normalisation they become 0 for everyone. They are excluded here, not
because they were computed wrong (they were), but because they structurally
cannot rank anything.

CLI
---
    py -3.13 research.py --horizon 7
    py -3.13 research.py --horizon 30 --folds 6
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

DB_URL = os.environ.get(
    "MARKET_DB_URL", "mysql+pymysql://root:admin@localhost:3306/market_data"
)

MIN_NAMES_PER_DATE = 30      # a cross-section smaller than this is not a market
MIN_TRAIN_DATES = 250        # ~1 year before the first evaluation fold


def get_engine():
    return create_engine(DB_URL)


# --- FEATURES ----------------------------------------------------------------

def load_panel(engine):
    """Load the full panel, one row per (ticker, date)."""
    print("Loading panel from MariaDB...", flush=True)
    df = pd.read_sql(
        "SELECT ticker, date, open, high, low, close, volume, "
        "sma_50, sma_200, rsi_14, macd_hist, bb_upper, bb_lower, atr, "
        "nifty_close, daily_sentiment_score "
        "FROM daily_stock_data ORDER BY ticker, date",
        engine,
    )
    df["date"] = pd.to_datetime(df["date"])
    print(f"  {len(df):,} rows, {df.ticker.nunique()} tickers, "
          f"{df.date.nunique()} dates", flush=True)
    return df


def build_features(df, horizon):
    """Per-ticker features, then a per-date cross-sectional target.

    Every rolling operation is grouped by ticker. train.py's versions were
    positional on a frame that interleaves all 500 tickers, so they compared
    one company's history to another's.
    """
    print("Building features (grouped by ticker)...", flush=True)
    df = df.sort_values(["ticker", "date"]).copy()
    g = df.groupby("ticker", sort=False)

    close = df["close"]

    # --- momentum family -----------------------------------------------------
    # 12-1: the classic cross-sectional momentum factor. Skips the most recent
    # month because that window is dominated by short-term reversal.
    df["mom_12_1"] = g["close"].transform(lambda s: s.shift(21) / s.shift(252) - 1)
    df["mom_3m"] = g["close"].transform(lambda s: s / s.shift(63) - 1)
    df["rev_1m"] = g["close"].transform(lambda s: s / s.shift(21) - 1)
    df["rev_1w"] = g["close"].transform(lambda s: s / s.shift(5) - 1)

    # --- trend / mean reversion ---------------------------------------------
    df["sma_50_dist"] = (close - df["sma_50"]) / df["sma_50"]
    df["sma_200_dist"] = (close - df["sma_200"]) / df["sma_200"]
    bb_width = (df["bb_upper"] - df["bb_lower"])
    df["bb_position"] = np.where(bb_width > 0, (close - df["bb_lower"]) / bb_width, np.nan)
    df["macd_norm"] = df["macd_hist"] / close
    df["rsi"] = df["rsi_14"]

    # --- volatility ----------------------------------------------------------
    df["atr_norm"] = df["atr"] / close
    df["vol_21"] = g["close"].transform(
        lambda s: s.pct_change().rolling(21).std())

    # --- volume --------------------------------------------------------------
    # Ratio to own recent average, so it is comparable across tickers.
    df["vol_ratio"] = df["volume"] / g["volume"].transform(
        lambda s: s.rolling(21).mean())
    df["dollar_vol"] = np.log1p(close * df["volume"])

    # --- relative strength vs index (properly per ticker) --------------------
    nifty = df.groupby("date")["nifty_close"].first()
    nifty_21 = (nifty / nifty.shift(21) - 1).rename("nifty_21")
    df = df.merge(nifty_21, left_on="date", right_index=True, how="left")
    df["rel_strength_21"] = df["rev_1m"] - df["nifty_21"]

    df["sentiment"] = df["daily_sentiment_score"]

    # --- forward target, per ticker -----------------------------------------
    df["fwd_return"] = g["close"].transform(lambda s: s.shift(-horizon) / s - 1)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


FEATURES = [
    "mom_12_1", "mom_3m", "rev_1m", "rev_1w",
    "sma_50_dist", "sma_200_dist", "bb_position", "macd_norm", "rsi",
    "atr_norm", "vol_21", "vol_ratio", "dollar_vol",
    "rel_strength_21", "sentiment",
]


def cross_sectionalise(df, features=FEATURES):
    """Rank-normalise features and the target within each date.

    Both become percentiles in [0,1], which removes the level/scale problem a
    pooled model otherwise has, and makes the target a pure ordering task.
    """
    print("Cross-sectionalising by date...", flush=True)
    df = df.dropna(subset=["fwd_return"]).copy()

    counts = df.groupby("date")["ticker"].transform("size")
    df = df[counts >= MIN_NAMES_PER_DATE].copy()

    gd = df.groupby("date", sort=False)
    for col in features:
        df[f"z_{col}"] = gd[col].rank(pct=True)
    df["y_rank"] = gd["fwd_return"].rank(pct=True)

    return df


# --- METRICS -----------------------------------------------------------------

def evaluate(df, score_col, y_col="y_rank", ret_col="fwd_return"):
    """Rank IC, IC-IR and decile spread, computed per date then averaged."""
    ics, spreads, hits = [], [], []

    for _, g in df.groupby("date", sort=False):
        if len(g) < MIN_NAMES_PER_DATE:
            continue
        s, y = g[score_col], g[y_col]
        if s.nunique() < 2:
            ics.append(0.0)                 # a constant ranks nothing
        else:
            ics.append(s.rank().corr(y.rank()))

        k = max(1, len(g) // 10)
        srt = g.sort_values(score_col)
        top = srt[ret_col].tail(k).mean()
        bot = srt[ret_col].head(k).mean()
        spreads.append(top - bot)
        hits.append((srt[ret_col].tail(k) > 0).mean())

    ics = pd.Series(ics).dropna()
    spreads = pd.Series(spreads).dropna()

    return {
        "dates": len(ics),
        "rank_ic": float(ics.mean()) if len(ics) else np.nan,
        "ic_ir": float(ics.mean() / ics.std()) if len(ics) > 1 and ics.std() else np.nan,
        "ic_pos_rate": float((ics > 0).mean()) if len(ics) else np.nan,
        "decile_spread": float(spreads.mean()) if len(spreads) else np.nan,
        "top_decile_hit": float(pd.Series(hits).mean()) if hits else np.nan,
    }


# --- PURGED WALK-FORWARD -----------------------------------------------------

def walk_forward_folds(dates, horizon, n_folds, min_train=MIN_TRAIN_DATES):
    """Expanding-window folds with a purge gap of `horizon` bars.

    The gap is what stops a training row's forward target from overlapping the
    test window. Without it, every fold boundary leaks.
    """
    dates = np.array(sorted(dates))
    n = len(dates)
    usable = n - min_train - horizon
    if usable <= 0:
        return []
    fold_size = usable // n_folds
    if fold_size < 5:
        return []

    folds = []
    for i in range(n_folds):
        train_end = min_train + i * fold_size
        test_start = train_end + horizon           # purge
        test_end = min(test_start + fold_size, n)
        if test_start >= n:
            break
        folds.append((dates[:train_end], dates[test_start:test_end]))
    return folds


# --- SIGNALS -----------------------------------------------------------------

def baseline_signals(test):
    """Simple, well-known signals. The model has to beat these to be worth it."""
    mom = test["z_mom_12_1"]
    rev_w = 1 - test["z_rev_1w"]
    lowvol = 1 - test["z_vol_21"]

    sig = {
        "constant (no skill)":   pd.Series(0.5, index=test.index),
        "12-1 momentum":         mom,
        "1-month reversal":      1 - test["z_rev_1m"],
        "1-week reversal":       rev_w,
        "low volatility":        lowvol,
        "RSI oversold":          1 - test["z_rsi"],
        "rel. strength":         test["z_rel_strength_21"],
    }

    # Equal-weight composites. Averaging percentile ranks is the standard way
    # to combine factors: no fitting, nothing to overfit, and it is robust when
    # each leg is individually weak but not correlated with the others.
    sig["momentum + 1w reversal"] = (mom + rev_w) / 2
    sig["momentum + low vol"] = (mom + lowvol) / 2
    sig["momentum x2 + 1w rev"] = (2 * mom + rev_w) / 3
    sig["mom + rev + lowvol"] = (mom + rev_w + lowvol) / 3
    return sig


def fit_models(train, test, seed=42):
    """Old approach vs new approach, same features, same folds."""
    import xgboost as xgb

    zcols = [f"z_{c}" for c in FEATURES]
    Xtr, Xte = train[zcols], test[zcols]
    out = {}

    common = dict(n_estimators=300, learning_rate=0.05, max_depth=5,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                  random_state=seed, n_jobs=-1)

    # A: the current approach — regress on raw return, squared/absolute error.
    m_raw = xgb.XGBRegressor(**common)
    m_raw.fit(Xtr, train["fwd_return"], verbose=False)
    out["XGB on raw return (current)"] = pd.Series(m_raw.predict(Xte), index=test.index)

    # B: the fix — regress on the cross-sectional percentile rank.
    m_rank = xgb.XGBRegressor(**common)
    m_rank.fit(Xtr, train["y_rank"], verbose=False)
    out["XGB on rank (new)"] = pd.Series(m_rank.predict(Xte), index=test.index)

    return out, dict(zip(zcols, m_rank.feature_importances_))


# --- MAIN --------------------------------------------------------------------

def run(horizon=7, n_folds=5):
    engine = get_engine()
    panel = load_panel(engine)
    panel = build_features(panel, horizon)
    data = cross_sectionalise(panel)

    zcols = [f"z_{c}" for c in FEATURES]
    data = data.dropna(subset=zcols + ["y_rank", "fwd_return"])
    print(f"  usable rows: {len(data):,} over {data.date.nunique()} dates\n", flush=True)

    folds = walk_forward_folds(data["date"].unique(), horizon, n_folds)
    if not folds:
        print("Not enough history for the requested folds.")
        return
    print(f"Purged walk-forward: {len(folds)} folds, {horizon}-bar purge gap\n",
          flush=True)

    results = {}
    importances = {}

    for i, (tr_dates, te_dates) in enumerate(folds, 1):
        train = data[data["date"].isin(tr_dates)]
        test = data[data["date"].isin(te_dates)].copy()
        if train.empty or test.empty:
            continue
        print(f"  fold {i}: train {len(train):>7,} rows to {tr_dates[-1].date()} | "
              f"test {len(test):>6,} rows from {te_dates[0].date()}", flush=True)

        signals = baseline_signals(test)
        models, imp = fit_models(train, test)
        signals.update(models)
        for k, v in imp.items():
            importances[k] = importances.get(k, 0) + v / len(folds)

        for name, score in signals.items():
            test["_s"] = score
            results.setdefault(name, []).append(evaluate(test, "_s"))

    print()
    report(results, horizon)
    return results, importances


def report(results, horizon):
    rows = []
    for name, folds in results.items():
        d = pd.DataFrame(folds)
        rows.append({
            "signal": name,
            "rank_ic": d["rank_ic"].mean(),
            "ic_ir": d["ic_ir"].mean(),
            "ic_pos": d["ic_pos_rate"].mean(),
            "spread": d["decile_spread"].mean(),
            "hit": d["top_decile_hit"].mean(),
        })
    out = pd.DataFrame(rows).sort_values("rank_ic", ascending=False)

    print("=" * 78)
    print(f" OUT-OF-SAMPLE RANKING PERFORMANCE  |  {horizon}-bar horizon")
    print("=" * 78)
    print(f"{'SIGNAL':<30}{'RANK IC':>10}{'IC-IR':>8}{'IC>0':>8}"
          f"{'SPREAD':>10}{'TOP HIT':>10}")
    print("-" * 78)
    for _, r in out.iterrows():
        print(f"{r['signal']:<30}{r['rank_ic']:>+10.4f}{r['ic_ir']:>+8.2f}"
              f"{r['ic_pos']*100:>7.0f}%{r['spread']*100:>+9.2f}%"
              f"{r['hit']*100:>9.1f}%")
    print("-" * 78)
    print(" rank IC  > 0.02 is real, > 0.05 is good     SPREAD is gross of costs")
    print(" IC-IR    consistency of the IC across dates (higher = more reliable)")
    print(" IC>0     share of dates the signal ordered correctly at all")
    print("=" * 78)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Purged walk-forward ranking research")
    p.add_argument("--horizon", type=int, default=7, help="forward bars")
    p.add_argument("--folds", type=int, default=5)
    args = p.parse_args()
    run(horizon=args.horizon, n_folds=args.folds)
