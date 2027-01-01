"""
Prediction accountability log.

Every prediction the system serves is written here the moment it is made, and
scored exactly once, later, when its horizon has actually matured. Rows are
never rewritten after they resolve, except to correct a grade that was measured
across a stock split; see regrade(), which keeps the original.

This is the only evaluation in the project that cannot be inflated by in-sample
fit: at the time each row is written, the outcome does not exist yet. Compare
that to model_performance, which scores the model over data it was trained on.

Horizon convention
------------------
`horizon_days` counts TRADING BARS, not calendar days, so that resolution is
identical to the training target:

    target_return_7d = close.shift(-7) / close - 1      # 7 bars forward

Resolving on calendar days would measure something the model was never trained
to predict.

CLI
---
    py -3.13 prediction_log.py --init
    py -3.13 prediction_log.py --resolve
    py -3.13 prediction_log.py --scorecard
"""

import argparse
import hashlib
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import bindparam, create_engine, text

from db import get_engine, database_url  # noqa: E402

# Cross-sectional stats (rank IC, decile spread) need a real cross-section.
# Dates with fewer names than this are skipped rather than reported as noise.
MIN_NAMES_FOR_CROSS_SECTION = 10





SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_log (
    id                  BIGINT AUTO_INCREMENT PRIMARY KEY,
    ticker              VARCHAR(32)  NOT NULL,
    made_on             DATE         NOT NULL,
    horizon_days        SMALLINT     NOT NULL,
    predicted_return    DOUBLE       NOT NULL,
    price_at_prediction DOUBLE       NOT NULL,
    model_version       VARCHAR(64)  NOT NULL,
    created_at          DATETIME     NOT NULL,
    resolved_on         DATE         NULL,
    realized_return     DOUBLE       NULL,
    price_at_resolution DOUBLE       NULL,
    direction_correct   TINYINT      NULL,
    abs_error           DOUBLE       NULL,
    UNIQUE KEY uq_prediction (ticker, made_on, horizon_days),
    KEY idx_unresolved (resolved_on),
    KEY idx_made_on (made_on)
) ENGINE=InnoDB;
"""


def ensure_schema(engine):
    with engine.begin() as conn:
        conn.execute(text(SCHEMA))
        conn.execute(text(CORRECTIONS_SCHEMA))


def model_fingerprint(*paths):
    """Short content hash of the model files, so every logged call is
    attributable to the exact model that made it."""
    h = hashlib.sha256()
    for path in sorted(paths):
        if os.path.exists(path):
            with open(path, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:12]


# --- WRITE -------------------------------------------------------------------

# Re-running the nightly job must not rewrite a call that has already been
# scored. The IF(resolved_on IS NULL, ...) guard makes the history immutable
# once resolved, which is the whole point of the table.
_INSERT = text("""
    INSERT INTO prediction_log
        (ticker, made_on, horizon_days, predicted_return,
         price_at_prediction, model_version, created_at)
    VALUES
        (:ticker, :made_on, :horizon_days, :predicted_return,
         :price_at_prediction, :model_version, :created_at)
    ON DUPLICATE KEY UPDATE
        predicted_return    = IF(resolved_on IS NULL, VALUES(predicted_return),    predicted_return),
        price_at_prediction = IF(resolved_on IS NULL, VALUES(price_at_prediction), price_at_prediction),
        model_version       = IF(resolved_on IS NULL, VALUES(model_version),       model_version),
        created_at          = IF(resolved_on IS NULL, VALUES(created_at),          created_at);
""")


def log_predictions(engine, records, model_version):
    """
    records: iterable of dicts with keys
        ticker, made_on, horizon_days, predicted_return, price_at_prediction
    """
    rows = []
    now = datetime.now()
    for r in records:
        price = r.get("price_at_prediction")
        if price is None or not np.isfinite(float(price)) or float(price) <= 0:
            continue  # cannot score a call we have no entry price for
        rows.append({
            "ticker": str(r["ticker"]),
            "made_on": pd.to_datetime(r["made_on"]).date(),
            "horizon_days": int(r["horizon_days"]),
            "predicted_return": float(r["predicted_return"]),
            "price_at_prediction": float(price),
            "model_version": model_version,
            "created_at": now,
        })

    if not rows:
        return 0

    with engine.begin() as conn:
        conn.execute(_INSERT, rows)
    return len(rows)


# --- RESOLVE -----------------------------------------------------------------

_UPDATE = text("""
    UPDATE prediction_log
       SET resolved_on         = :resolved_on,
           realized_return     = :realized_return,
           price_at_resolution = :price_at_resolution,
           direction_correct   = :direction_correct,
           abs_error           = :abs_error
     WHERE id = :id
""")


def resolve_pending(engine):
    """Score every pending prediction whose horizon has now matured."""
    pending = pd.read_sql(
        "SELECT id, ticker, made_on, horizon_days, predicted_return, "
        "price_at_prediction FROM prediction_log WHERE resolved_on IS NULL",
        engine,
    )
    if pending.empty:
        print("[resolve] Nothing pending.")
        return 0

    pending["made_on"] = pd.to_datetime(pending["made_on"])
    tickers = pending["ticker"].unique().tolist()

    price_stmt = text(
        "SELECT ticker, date, close FROM daily_stock_data "
        "WHERE ticker IN :tickers ORDER BY ticker, date ASC"
    ).bindparams(bindparam("tickers", expanding=True))
    prices = pd.read_sql(price_stmt, engine, params={"tickers": tickers})
    prices["date"] = pd.to_datetime(prices["date"])

    updates = []
    for ticker, bars in prices.groupby("ticker", sort=False):
        bars = bars.reset_index(drop=True)
        # Positional index: made_on -> bar number, so +N is N trading bars.
        pos = {d: i for i, d in enumerate(bars["date"])}
        closes = bars["close"].astype(float).to_numpy()
        dates = bars["date"].to_numpy()

        for row in pending[pending["ticker"] == ticker].itertuples():
            i = pos.get(row.made_on)
            if i is None:
                continue  # feature bar not in price history (shouldn't happen)
            j = i + int(row.horizon_days)
            if j >= len(closes):
                continue  # horizon has not matured yet - leave pending

            exit_price = float(closes[j])
            if not np.isfinite(exit_price) or exit_price <= 0:
                continue

            # Measured between two bars of today's history, not against the
            # price stored with the call. After a split the stored one is on
            # the old scale and a flat stock would score as a 50% loss.
            entry_price = float(closes[i])
            if not np.isfinite(entry_price) or entry_price <= 0:
                continue
            realized = exit_price / entry_price - 1.0
            updates.append({
                "id": int(row.id),
                "resolved_on": pd.Timestamp(dates[j]).date(),
                "realized_return": realized,
                "price_at_resolution": exit_price,
                "direction_correct": int(
                    (float(row.predicted_return) > 0) == (realized > 0)
                ),
                "abs_error": abs(realized - float(row.predicted_return)),
            })

    if updates:
        with engine.begin() as conn:
            conn.execute(_UPDATE, updates)

    # A prediction is STRANDED when its TICKER has stopped producing bars while
    # the rest of the market moved on — delisted, renamed, or suspended. It can
    # never mature, and left in "pending" it drags the oldest-pending date
    # backwards and makes the wait look far longer than it is.
    #
    # The test is the ticker against the MARKET, not against its own call date:
    # a prediction made on the most recent bar has simply not had time yet, and
    # counting that as stranded would flag every fresh call.
    last_bar = prices.groupby("ticker")["date"].max()
    market_last = prices["date"].max()
    stale_cutoff = market_last - pd.Timedelta(days=14)
    resolved_ids = {u["id"] for u in updates}
    open_rows = pending[~pending["id"].isin(resolved_ids)]
    stranded = sum(
        1 for r in open_rows.itertuples()
        if last_bar.get(r.ticker) is not None
        and last_bar[r.ticker] < stale_cutoff
        and last_bar[r.ticker] <= r.made_on
    )

    still_pending = len(open_rows) - stranded
    print(f"[resolve] Scored {len(updates)} matured predictions.")
    if still_pending:
        live = [r.made_on for r in open_rows.itertuples()
                if last_bar.get(r.ticker) is not None
                and last_bar[r.ticker] >= stale_cutoff]
        oldest = min(live).date() if live else None
        print(f"[resolve] {still_pending} awaiting maturity"
              + (f" (oldest made_on {oldest})." if oldest else "."))
    if stranded:
        print(f"[resolve] {stranded} stranded: the ticker stopped producing bars "
              f"on or before the call date, so they can never mature.")
    return len(updates)


# --- CORRECT -----------------------------------------------------------------

CORRECTIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_log_corrections (
    prediction_id           BIGINT       NOT NULL PRIMARY KEY,
    corrected_at            DATETIME     NOT NULL,
    reason                  VARCHAR(200) NOT NULL,
    old_realized_return     DOUBLE       NULL,
    old_price_at_resolution DOUBLE       NULL,
    old_direction_correct   TINYINT      NULL,
    old_abs_error           DOUBLE       NULL,
    new_realized_return     DOUBLE       NULL
)
"""


def misgraded(engine, tolerance=0.02):
    """Scored calls whose grade disagrees with today's price history.

    Both prices are read from the same history here, so a gap means the grade
    was taken across a split. Anything else this finds is worth a look by hand.
    """
    df = pd.read_sql(text("""
        SELECT p.id, p.ticker, p.made_on, p.horizon_days, p.predicted_return,
               p.realized_return, a.close AS entry_close, b.close AS exit_close
          FROM prediction_log p
          JOIN daily_stock_data a ON a.ticker = p.ticker AND a.date = p.made_on
          JOIN daily_stock_data b ON b.ticker = p.ticker AND b.date = p.resolved_on
         WHERE p.resolved_on IS NOT NULL
    """), engine)
    df["regraded"] = df["exit_close"] / df["entry_close"] - 1.0
    return df[(df["regraded"] - df["realized_return"]).abs() > tolerance]


def regrade(engine, ids, reason):
    """Correct the grade of specific calls, keeping the old one.

    The one exception to "rows are never rewritten": the outcome was measured
    wrongly. What was predicted, when, and at what price is never touched, each
    call can be corrected once, and it takes explicit ids, so this cannot become
    a way to tidy up bad results.
    """
    with engine.begin() as conn:
        conn.execute(text(CORRECTIONS_SCHEMA))
    wrong = misgraded(engine).set_index("id")
    not_wrong = [i for i in ids if i not in wrong.index]
    if not_wrong:
        raise ValueError(f"not misgraded, refusing to change: {not_wrong}")

    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    with engine.begin() as conn:
        for i in ids:
            row = wrong.loc[i]
            new = float(row["regraded"])
            conn.execute(text("""
                INSERT INTO prediction_log_corrections
                SELECT id, :now, :reason, realized_return, price_at_resolution,
                       direction_correct, abs_error, :new
                  FROM prediction_log WHERE id = :id
            """), {"id": int(i), "now": now, "reason": reason[:200], "new": new})
            conn.execute(text("""
                UPDATE prediction_log
                   SET realized_return = :new, price_at_resolution = :exit,
                       direction_correct = :ok, abs_error = :err
                 WHERE id = :id
            """), {"id": int(i), "new": new, "exit": float(row["exit_close"]),
                   "ok": int((float(row["predicted_return"]) > 0) == (new > 0)),
                   "err": abs(new - float(row["predicted_return"]))})
    print(f"[regrade] Corrected {len(ids)} calls; old grades kept in "
          f"prediction_log_corrections.")
    return len(ids)


# --- SCORE -------------------------------------------------------------------

def _rank_ic(group):
    if len(group) < MIN_NAMES_FOR_CROSS_SECTION:
        return np.nan
    return group["predicted_return"].rank().corr(group["realized_return"].rank())


def _decile_spread(group):
    if len(group) < MIN_NAMES_FOR_CROSS_SECTION:
        return np.nan
    k = max(1, len(group) // 10)
    # Predicted returns are decile means, so about fifty names tie at each end.
    # Taking exactly k by sort order picked among them arbitrarily, and the same
    # data scored anywhere from 0.009 to 0.018. Include every name tied with the
    # k-th instead, so the answer depends only on the data.
    pred = group["predicted_return"]
    top = group["realized_return"][pred >= pred.nlargest(k).iloc[-1]]
    bottom = group["realized_return"][pred <= pred.nsmallest(k).iloc[-1]]
    return top.mean() - bottom.mean()


def scorecard(engine, ticker=None, since=None):
    """Out-of-sample performance of predictions actually served."""
    sql = ("SELECT ticker, made_on, horizon_days, predicted_return, "
           "realized_return, direction_correct, abs_error "
           "FROM prediction_log WHERE resolved_on IS NOT NULL")
    params = {}
    if ticker:
        sql += " AND ticker = :ticker"
        params["ticker"] = ticker
    if since:
        sql += " AND made_on >= :since"
        params["since"] = since

    df = pd.read_sql(text(sql), engine, params=params)
    if df.empty:
        return {"status": "no_data",
                "message": "No predictions have matured yet."}

    out = {"status": "ok", "horizons": {}}
    for horizon, h in df.groupby("horizon_days"):
        by_date = h.groupby("made_on")
        ics = by_date.apply(_rank_ic, include_groups=False).dropna()
        spreads = by_date.apply(_decile_spread, include_groups=False).dropna()

        stats = {
            "n_resolved": int(len(h)),
            "n_dates": int(h["made_on"].nunique()),
            "hit_rate": float(h["direction_correct"].mean()),
            "mae": float(h["abs_error"].mean()),
            # Bias check: a permabull shows mean_predicted >> 0 regardless of
            # what the market actually did.
            "mean_predicted": float(h["predicted_return"].mean()),
            "mean_realized": float(h["realized_return"].mean()),
            # The metric that matters: does the RANKING work?
            "rank_ic": float(ics.mean()) if len(ics) else None,
            "rank_ic_stability": (
                float(ics.mean() / ics.std()) if len(ics) > 1 and ics.std() else None
            ),
            # Economic value: top decile minus bottom decile, per date.
            "decile_spread": float(spreads.mean()) if len(spreads) else None,
        }
        out["horizons"][int(horizon)] = stats

    return out


def print_scorecard(engine, ticker=None, since=None):
    card = scorecard(engine, ticker=ticker, since=since)
    if card["status"] != "ok":
        print(f"[scorecard] {card['message']}")
        return

    scope = ticker or "ALL TICKERS"
    print("\n" + "=" * 62)
    print(f" LIVE SCORECARD (out-of-sample)  |  {scope}")
    print("=" * 62)

    for horizon, s in sorted(card["horizons"].items()):
        print(f"\n  {horizon}-bar horizon   "
              f"({s['n_resolved']} calls over {s['n_dates']} dates)")
        print(f"    directional hit rate : {s['hit_rate']*100:6.2f} %   "
              f"(coin flip = 50.00 %)")
        print(f"    mean abs error       : {s['mae']*100:6.2f} %")
        print(f"    mean predicted       : {s['mean_predicted']*100:+6.2f} %")
        print(f"    mean realized        : {s['mean_realized']*100:+6.2f} %   "
              f"<- gap = model bias")
        if s["rank_ic"] is not None:
            print(f"    rank IC              : {s['rank_ic']:+6.4f}   "
                  f"(> 0.02 is real, > 0.05 is good)")
        if s["rank_ic_stability"] is not None:
            print(f"    IC stability         : {s['rank_ic_stability']:+6.2f}")
        if s["decile_spread"] is not None:
            print(f"    top-bottom decile    : {s['decile_spread']*100:+6.2f} %   "
                  f"<- gross of costs")
    print("\n" + "=" * 62 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prediction accountability log")
    parser.add_argument("--init", action="store_true", help="create the table")
    parser.add_argument("--resolve", action="store_true", help="score matured calls")
    parser.add_argument("--scorecard", action="store_true", help="print the report")
    parser.add_argument("--ticker", type=str, help="restrict scorecard to one ticker")
    parser.add_argument("--since", type=str, help="restrict scorecard to made_on >= YYYY-MM-DD")
    parser.add_argument("--misgraded", action="store_true",
                        help="list grades that disagree with the price history")
    parser.add_argument("--regrade", type=int, nargs="+", metavar="ID",
                        help="correct these misgraded calls, keeping the old grade")
    parser.add_argument("--reason", type=str, default="graded across a stock split")
    args = parser.parse_args()

    eng = get_engine()

    if args.regrade:
        regrade(eng, args.regrade, args.reason)
    if args.misgraded:
        found = misgraded(eng)
        print(f"[misgraded] {len(found)}")
        if len(found):
            print(found.to_string(index=False))

    if args.init or args.resolve:
        ensure_schema(eng)
        print("[init] prediction_log ready.")
    if args.resolve:
        resolve_pending(eng)
    if args.scorecard:
        print_scorecard(eng, ticker=args.ticker, since=args.since)
    if not (args.init or args.resolve or args.scorecard
            or args.misgraded or args.regrade):
        parser.print_help()
