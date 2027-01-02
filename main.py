from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import bindparam, create_engine, text
import os
import pandas as pd
import numpy as np
import requests
import io
import prediction_log as plog
import portfolio as pf
import exits as ex
import thesis as th
import news_feeds as nf
import digest as dg
import signals as sig
import next_day as nd
import overnight as on

from db import get_engine  # connection resolved in one place

app = FastAPI(title="Nexus Quant Engine API")

# The UI is deployed on Vercel while this API runs on a home machine, so the
# allowed origins have to be configurable per environment.
#
#   ALLOWED_ORIGINS="https://your-app.vercel.app,http://localhost:3000"
#
# Note: "*" and allow_credentials=True together are invalid per the CORS spec —
# a browser rejects a wildcard when credentials are in play. Credentials are
# therefore only enabled once the origins are explicit.
_origins_env = os.environ.get("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = [o.strip() for o in _origins_env.split(",") if o.strip()]
_wildcard = ALLOWED_ORIGINS == ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=not _wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)

def _records(df: pd.DataFrame):
    """DataFrame -> JSON-safe records.

    NaN is not valid JSON, and it is unavoidable here: indicator columns are
    NULL during their warm-up window and for any bar ingested before features
    have run. Serialising those directly returns a 500 for the whole endpoint.
    """
    return df.replace({np.nan: None}).astype(object).where(pd.notnull(df), None).to_dict(orient="records")





# --- KEY PROTECTION ---
# Market data is open. Two things are not: anything that changes data, and
# anything that says what the owner holds. Once this API lives on a
# permanent public URL rather than a tunnel that rotates and goes dark, the URL
# stops being a secret, and /api/portfolio/transaction writes to the one table
# in the system that cannot be rebuilt from public sources.
#
# CORS does not help here: it is a browser policy, so it stops a page on
# another site calling this API and stops nothing else.
#
# If WRITE_KEY is unset, both are refused outright rather than left open.
# Failing closed is the only safe default for a credential that might simply
# not have been configured yet.
WRITE_KEY = os.environ.get("WRITE_KEY", "")


def require_write_key(x_write_key: str = Header(default="")):
    if not WRITE_KEY:
        raise HTTPException(
            status_code=503,
            detail="Locked: WRITE_KEY is not configured on the server.")
    if not has_owner_key(x_write_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Write-Key.")
    return True


def has_owner_key(x_write_key: str = Header(default="")) -> bool:
    """Whether the caller holds the key, for endpoints that are only part private."""
    # compare_digest rather than ==, so a wrong key cannot be discovered one
    # character at a time from response timing. Compared as bytes because the
    # str form raises on non-ASCII input, which a caller controls.
    import hmac
    return bool(WRITE_KEY) and hmac.compare_digest(
        x_write_key.encode("utf-8"), WRITE_KEY.encode("utf-8"))


# --- DYNAMIC MASTER DIRECTORY FETCHER ---
def fetch_live_market_universe():
    print("🌐 Connecting to NSE Archives to fetch live market universe...")
    url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/csv"
    }
    try:
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code == 200:
            df = pd.read_csv(io.StringIO(response.text))
            market_map = {}
            for industry, group in df.groupby("Industry"):
                tickers = [f"{sym.strip()}.NS" for sym in group["Symbol"].tolist()]
                clean_industry = str(industry).strip().title()
                market_map[clean_industry] = tickers
            print(f"✅ Successfully mapped {len(df)} live assets.")
            return market_map
    except Exception as e:
        print(f"❌ Failed to fetch from NSE: {e}")
        
    return {"Fallback Sector": ["RELIANCE.NS", "TCS.NS"]}

_MARKET_MAP_CACHE = None


def market_map():
    """The NSE directory, fetched on first use and then held.

    This used to run at import. On a long-lived server that meant one slow
    start; on a serverless host it is a network call on every cold start, and
    if NSE was unreachable at that moment the process served a two-stock
    fallback for the rest of its life with no way to recover.
    """
    global _MARKET_MAP_CACHE
    if _MARKET_MAP_CACHE is None:
        _MARKET_MAP_CACHE = fetch_live_market_universe()
    return _MARKET_MAP_CACHE

# --- API ENDPOINTS ---
@app.get("/api/market-structure")
async def get_market_structure():
    """Sectors and their tickers, from the registry.

    This used to merge the registry with a live download of NSE's index CSV.
    That download is redundant -- seed_registry.py builds ticker_registry from
    the same file -- and it was the slowest call the dashboard made: 1.3s on a
    cold function, because every cold start re-fetched it from NSE before
    answering. It also meant the sector list could disagree with the tickers
    the engine actually holds data for, and that an NSE outage degraded a page
    that needs nothing from NSE.

    The registry is now the only source. market_map() remains as a fallback
    for a database that has not been seeded yet.
    """
    engine = get_engine()
    try:
        df = pd.read_sql(
            "SELECT ticker, sector, company_name FROM ticker_registry WHERE is_active = 1",
            engine)
        combined_map = {}
        for _, row in df.iterrows():
            sector = str(row['sector']).strip()
            ticker = str(row['ticker']).strip()
            combined_map.setdefault(sector, []).append(ticker)
        if not combined_map:
            return {"sectors": market_map()}
        for sector in combined_map:
            combined_map[sector] = sorted(set(combined_map[sector]))
        names = {t: n for t, n in zip(df["ticker"], df["company_name"]) if n}
        return {"sectors": combined_map, "names": names}
    except Exception:
        return {"sectors": market_map()}

@app.get("/api/dashboard/home")
async def get_home_recommendations():
    engine = get_engine()
    query = text("""
        SELECT p.ticker, p.predicted_return_7d, p.predicted_return_30d, r.company_name, r.sector
        FROM latest_predictions p
        JOIN ticker_registry r ON p.ticker = r.ticker
        WHERE p.prediction_date = (SELECT MAX(prediction_date) FROM latest_predictions p2 WHERE p2.ticker = p.ticker)
        ORDER BY p.predicted_return_30d DESC LIMIT 4
    """)
    try:
        with engine.connect() as conn:
            result = conn.execute(query).mappings().fetchall()
            return {"top_picks": [dict(row) for row in result]}
    except Exception:
        return {"top_picks": []}

@app.post("/api/asset/jit-trigger/{ticker}")
async def trigger_jit_pipeline(ticker: str):
    """Report whether an asset is ready. It no longer builds one on demand.

    This used to shell out to `py -3.13 ingest.py --ticker ...` and run the
    whole pipeline inside the request: Windows-only, several minutes long, and
    holding the event loop the entire time. None of that survives a move to a
    serverless host.

    The universe is now whatever the nightly job ranked, which is the full
    NIFTY 500. Anything outside it returns a plain answer instead of silently
    doing nothing.
    """
    ticker = ticker.upper()
    engine = get_engine()
    with engine.connect() as conn:
        has_prices = conn.execute(text(
            "SELECT 1 FROM daily_stock_data WHERE ticker = :t LIMIT 1"),
            {"t": ticker}).fetchone()
        has_rank = conn.execute(text(
            "SELECT 1 FROM stock_rankings WHERE ticker = :t LIMIT 1"),
            {"t": ticker}).fetchone()

    if has_prices:
        return {"status": "ready",
                "ranked": bool(has_rank),
                "message": "Asset is in the universe."}

    return {
        "status": "unavailable",
        "ranked": False,
        "message": (f"{ticker} is not in the tracked universe. The nightly job "
                    f"covers the NIFTY 500; add it to ticker_registry and it "
                    f"will be picked up on the next run."),
    }


@app.get("/api/asset/data/{ticker}")
async def get_asset_data(ticker: str):
    ticker = ticker.upper()
    engine = get_engine()
    try:
        # Bound parameters, not interpolation. This endpoint takes the
        # ticker from the URL path and the API is public, so a quote in
        # that string reached the SQL parser: RELIANCE.NS' OR '1'='1
        # returned rows, and a bare apostrophe returned a 500 carrying
        # the query back out.
        prices_df = pd.read_sql(
            text("SELECT date, close, sma_50, bb_upper, bb_lower, rsi_14, macd, "
                 "macd_signal, macd_hist FROM daily_stock_data "
                 "WHERE ticker = :t ORDER BY date DESC LIMIT 100"),
            engine, params={"t": ticker})
        news_df = pd.read_sql(
            text("SELECT title, publisher, url, article_sentiment "
                 "FROM stock_news WHERE ticker = :t "
                 "ORDER BY ABS(article_sentiment) DESC, date DESC LIMIT 4"),
            engine, params={"t": ticker})
        
        with engine.connect() as conn:
            pred = conn.execute(text("SELECT predicted_return_7d, predicted_return_30d, justification, shap_values FROM latest_predictions WHERE ticker=:t ORDER BY prediction_date DESC LIMIT 1"), {"t": ticker}).fetchone()
            perf = conn.execute(text("SELECT win_rate_7d, mae_7d, win_rate_30d, mae_30d FROM model_performance WHERE ticker=:t"), {"t": ticker}).fetchone()
            
        return {
            "ticker": ticker,
            "chart_data": _records(prices_df),
            "news": _records(news_df),
            "predictions": {
                "pred_7d": pred[0] if pred else None, 
                "pred_30d": pred[1] if pred else None,
                "justification": pred[2] if pred else "No AI justification available.",
                "shap_values": pred[3] if pred else None
            },
            "performance": {
                "win_rate_7d": perf[0] if perf else None, "mae_7d": perf[1] if perf else None,
                "win_rate_30d": perf[2] if perf else None, "mae_30d": perf[3] if perf else None
            }
        }
    except Exception as e:
        print(f"Asset data error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=f"Data fetch failed for {ticker}.")

# The in-sample backtest endpoint was removed here. It ran the saved model over
# the same history it was fitted to and drew an equity curve that could not
# lose, which is worse than no backtest. research.py and research_pit.py do the
# honest version under purged walk-forward CV. Removing it also drops xgboost
# from the API's dependencies entirely.


@app.get("/api/portfolio/generate")
async def generate_portfolio(amount: float = 100000.0):
    engine = get_engine()
    try:
        query = text("""
            SELECT p.ticker, p.predicted_return_30d, r.sector, r.company_name
            FROM latest_predictions p
            JOIN ticker_registry r ON p.ticker = r.ticker
            WHERE p.prediction_date = (SELECT MAX(prediction_date) FROM latest_predictions p2 WHERE p2.ticker = p.ticker)
            AND p.predicted_return_30d > 0
            ORDER BY p.predicted_return_30d DESC
        """)
        
        with engine.connect() as conn:
            predictions = conn.execute(query).mappings().fetchall()
            
        if not predictions:
            raise HTTPException(status_code=400, detail="No positive predictions available right now.")

        target_stocks = 5
        selected_stocks = []
        sector_counts = {}
        
        for row in predictions:
            sector = row['sector']
            if sector_counts.get(sector, 0) < 1:
                selected_stocks.append(dict(row))
                sector_counts[sector] = 1
            if len(selected_stocks) >= target_stocks:
                break
                
        if len(selected_stocks) < 2:
            raise HTTPException(status_code=400, detail="Not enough diverse data to build a safe portfolio.")
            
        tickers = [s['ticker'] for s in selected_stocks]
        # expanding=True binds the list as real parameters instead of
        # pasting a quoted string together.
        price_query = text("""
            SELECT ticker, close
            FROM daily_stock_data
            WHERE ticker IN :tickers
            AND date = (SELECT MAX(date) FROM daily_stock_data WHERE ticker = daily_stock_data.ticker)
        """).bindparams(bindparam("tickers", expanding=True))

        prices = {}
        with engine.connect() as conn:
            price_rows = conn.execute(
                price_query, {"tickers": tickers}).mappings().fetchall()
            for row in price_rows:
                prices[row['ticker']] = row['close']
                
        allocation_per_stock = amount / len(selected_stocks)
        portfolio = []
        total_invested = 0
        
        for stock in selected_stocks:
            ticker = stock['ticker']
            price = prices.get(ticker, 0)
            if price > 0:
                shares = int(allocation_per_stock // price)
                invested = shares * price
                total_invested += invested
                
                portfolio.append({
                    "ticker": ticker,
                    "company_name": stock['company_name'],
                    "sector": stock['sector'],
                    "expected_30d_return": stock['predicted_return_30d'],
                    "current_price": round(price, 2),
                    "shares": shares,
                    "allocated_amount": round(invested, 2)
                })
                
        cash_remaining = amount - total_invested
        weighted_return = sum((item['allocated_amount'] / total_invested) * item['expected_30d_return'] for item in portfolio) if total_invested > 0 else 0
            
        return {
            "initial_investment": amount,
            "invested_capital": round(total_invested, 2),
            "cash_remaining": round(cash_remaining, 2),
            "projected_30d_return": round(weighted_return, 4),
            "holdings": portfolio
        }
        
    except Exception as e:
        print(f"Portfolio generator error: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate portfolio.")

# --- ACCOUNTABILITY: OUT-OF-SAMPLE TRACK RECORD ---
# Everything else in this API reports how the model scored on data it was
# trained on. These two endpoints report how it scored on calls it actually
# served, graded after the fact. Treat them as the only honest numbers here.

@app.get("/api/scorecard")
async def get_scorecard(since: str = None):
    """Live, out-of-sample track record across every logged prediction."""
    engine = get_engine()
    try:
        return plog.scorecard(engine, since=since)
    except Exception as e:
        print(f"Scorecard error: {e}")
        raise HTTPException(status_code=500, detail="Failed to build scorecard.")


@app.get("/api/scorecard/{ticker}")
async def get_ticker_scorecard(ticker: str, since: str = None):
    """Same, restricted to one asset."""
    engine = get_engine()
    try:
        return plog.scorecard(engine, ticker=ticker.upper(), since=since)
    except Exception as e:
        print(f"Scorecard error: {e}")
        raise HTTPException(status_code=500, detail="Failed to build scorecard.")


@app.get("/api/scorecard/{ticker}/history")
async def get_ticker_prediction_history(ticker: str, limit: int = 50):
    """Every resolved call for one asset: what we said, what happened."""
    engine = get_engine()
    query = text("""
        SELECT made_on, horizon_days, predicted_return, realized_return,
               resolved_on, direction_correct, price_at_prediction,
               price_at_resolution, model_version
          FROM prediction_log
         WHERE ticker = :t AND resolved_on IS NOT NULL
         ORDER BY made_on DESC, horizon_days ASC
         LIMIT :lim
    """)
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                query, {"t": ticker.upper(), "lim": int(limit)}
            ).mappings().fetchall()
        return {"ticker": ticker.upper(), "history": [dict(r) for r in rows]}
    except Exception as e:
        print(f"Prediction history error: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch history.")


# --- PORTFOLIO: POSITIONS, P&L AND TAX LOTS ---
# Transactions are the only stored truth; everything below is derived by
# replaying them FIFO, so a bug fixed here retroactively corrects all history.
#
# Every endpoint here needs the key. They were readable by anyone with the URL,
# and the repository that documents those URLs is now public.

@app.get("/api/portfolio/positions", dependencies=[Depends(require_write_key)])
async def get_portfolio_positions():
    """Open positions with cost basis, unrealised P&L and LTCG timing."""
    try:
        return pf.get_positions(get_engine())
    except Exception as e:
        print(f"Positions error: {e}")
        raise HTTPException(status_code=500, detail="Failed to load positions.")


@app.get("/api/portfolio/summary", dependencies=[Depends(require_write_key)])
async def get_portfolio_summary():
    try:
        return pf.portfolio_summary(get_engine())
    except Exception as e:
        print(f"Portfolio summary error: {e}")
        raise HTTPException(status_code=500, detail="Failed to summarise portfolio.")


@app.get("/api/portfolio/realised", dependencies=[Depends(require_write_key)])
async def get_portfolio_realised(fy: int = None):
    """Realised gains, optionally for one Indian financial year (Apr-Mar)."""
    try:
        rows = pf.get_realised(get_engine(), fy)
        return {"realised": [
            {"ticker": r["ticker"], "buy_date": str(r["buy_date"]),
             "sell_date": str(r["sell_date"]), "quantity": float(r["quantity"]),
             "buy_price": float(r["buy_price"]), "sell_price": float(r["sell_price"]),
             "gain": float(r["gain"]), "term": r["term"],
             "holding_days": r["holding_days"]}
            for r in rows]}
    except Exception as e:
        print(f"Realised error: {e}")
        raise HTTPException(status_code=500, detail="Failed to load realised gains.")


@app.get("/api/portfolio/tax", dependencies=[Depends(require_write_key)])
async def get_portfolio_tax(fy: int = None):
    try:
        return pf.tax_summary(get_engine(), fy)
    except Exception as e:
        print(f"Tax summary error: {e}")
        raise HTTPException(status_code=500, detail="Failed to build tax summary.")


@app.post("/api/portfolio/transaction")
async def add_portfolio_transaction(
    ticker: str, txn_type: str, quantity: float, price: float,
    txn_date: str = None, fees: float = 0, notes: str = None,
    _: bool = Depends(require_write_key),
):
    """Record a buy or sell. Rejects sells that exceed holdings."""
    from datetime import date as _date
    engine = get_engine()
    try:
        pf.ensure_schema(engine)
        pf.record_transaction(engine, ticker, txn_date or _date.today(),
                              txn_type, quantity, price, fees, notes)
        return {"status": "recorded", "positions": pf.get_positions(engine)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"Transaction error: {e}")
        raise HTTPException(status_code=500, detail="Failed to record transaction.")


# --- RANKING: THE SHORTLIST ---
# Backed by a factor composite, not the XGBoost model. Purged walk-forward CV
# (research.py) showed 12-1 momentum beating the model at both horizons, so the
# model does not drive the ranking. Returns quoted are what each decile has
# HISTORICALLY produced, not a forecast for the individual stock.

@app.get("/api/rankings")
async def get_rankings(horizon: int = 30, limit: int = 25):
    try:
        return {"horizon_days": horizon,
                "signal_version": sig.MODEL_VERSION,
                "picks": sig.top_picks(get_engine(), horizon, limit)}
    except Exception as e:
        print(f"Rankings error: {e}")
        raise HTTPException(status_code=500, detail="Failed to load rankings.")


@app.get("/api/rankings/{ticker}")
async def get_ticker_ranking(ticker: str):
    """Where this stock sits in the universe, at both horizons."""
    engine = get_engine()
    query = text("""
        SELECT r.horizon_days, r.rank_pos, r.universe, r.decile, r.score,
               r.mom_12_1, r.rev_1w, r.as_of,
               c.mean_return, c.median_return, c.hit_rate,
               c.p25_return, c.p75_return
          FROM stock_rankings r
          LEFT JOIN decile_calibration c
                 ON c.horizon_days = r.horizon_days AND c.decile = r.decile
                AND c.signal_version = r.signal_version
         WHERE r.ticker = :t
           AND r.as_of = (SELECT MAX(as_of) FROM stock_rankings WHERE ticker = :t)
    """)
    try:
        with engine.connect() as conn:
            rows = conn.execute(query, {"t": ticker.upper()}).mappings().fetchall()
        return {
            "ticker": ticker.upper(),
            "signal_version": sig.MODEL_VERSION,
            "rankings": [dict(r) for r in rows],
            "note": ("Returns are the historical distribution for this decile, "
                     "not a point forecast for this stock."),
        }
    except Exception as e:
        print(f"Ticker ranking error: {e}")
        raise HTTPException(status_code=500, detail="Failed to load ranking.")


# --- FUNDAMENTALS: THE EVIDENCE BEHIND A BUY CASE ---

@app.get("/api/fundamentals/{ticker}")
async def get_fundamentals(ticker: str):
    """Valuation, profitability, growth and leverage, with sector percentiles.

    A raw P/E means little on its own; what makes it evidence is where it sits
    against the company's own sector, so each metric is returned with its
    percentile rank inside that sector.
    """
    ticker = ticker.upper()
    engine = get_engine()
    metrics = ["trailing_pe", "forward_pe", "price_to_book", "peg_ratio",
               "return_on_equity", "profit_margin", "operating_margin",
               "revenue_growth", "earnings_growth", "debt_to_equity",
               "dividend_yield", "market_cap"]
    try:
        row = pd.read_sql(
            text("SELECT * FROM fundamentals WHERE ticker = :t"),
            engine, params={"t": ticker})
        if row.empty:
            return {"ticker": ticker, "available": False,
                    "message": "No fundamentals stored for this asset yet."}
        rec = _records(row)[0]

        peers = pd.DataFrame()
        if rec.get("sector"):
            peers = pd.read_sql(
                text("SELECT * FROM fundamentals WHERE sector = :s"),
                engine, params={"s": rec["sector"]})

        percentiles = {}
        for m in metrics:
            if m not in peers.columns or rec.get(m) is None:
                continue
            col = pd.to_numeric(peers[m], errors="coerce").dropna()
            if len(col) < 5:
                continue
            percentiles[m] = round(float((col < float(rec[m])).mean()), 4)

        return {
            "ticker": ticker,
            "available": True,
            "fundamentals": rec,
            "sector_percentiles": percentiles,
            "peer_count": int(len(peers)),
        }
    except Exception as e:
        print(f"Fundamentals error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail="Failed to load fundamentals.")


# --- TOMORROW'S RANGE ---
# A range meant to hold the next close 90% of the time, with its live record.

@app.get("/api/next-day")
async def get_next_day_scorecard():
    try:
        return nd.scorecard(get_engine())
    except Exception as e:
        print(f"Next-day scorecard error: {e}")
        raise HTTPException(status_code=500, detail="Failed to load the range record.")


@app.get("/api/next-day/{ticker}")
async def get_next_day(ticker: str):
    try:
        engine, ticker = get_engine(), ticker.upper()
        out = nd.for_ticker(engine, ticker)
        with engine.connect() as c:
            row = c.execute(text("SELECT company_name, sector FROM ticker_registry "
                                 "WHERE ticker = :t"), {"t": ticker}).fetchone()
        out["name"], out["industry"] = (row[0], row[1]) if row else (None, None)
        f = out.get("forecast")
        out["morning"] = (on.for_ticker(engine, ticker, f["as_of"], f["base_close"])
                          if f else None)
        out["morning_record"] = on.BACKTEST
        return out
    except Exception as e:
        print(f"Next-day error: {e}")
        raise HTTPException(status_code=500, detail="Failed to load the range.")


@app.get("/api/outlook")
async def get_outlook():
    """What is expected next session and why: the home page."""
    try:
        return on.outlook(get_engine())
    except Exception as e:
        print(f"Outlook error: {e}")
        raise HTTPException(status_code=500, detail="Failed to load the outlook.")


# --- EXITS: WHEN TO SELL ---
# Rules with measured expectancy, not a forecast of the peak. The backtest is
# blunt about the limitation: over 2022-2026 no variant beat simply holding on
# mean return, because the sample is a strong bull market. What the policy does
# give is a better median, a better win rate, and capped tail losses.

@app.get("/api/exits/review", dependencies=[Depends(require_write_key)])
async def get_exit_review():
    """Every open position against the exit policy, today."""
    try:
        rows = ex.check_positions(get_engine())
        return {
            "positions": rows,
            "policy": {
                "trailing_atr": ex.TRAIL_ATR, "hard_stop": ex.HARD_STOP,
                "profit_target": ex.TARGET, "time_stop_bars": ex.TIME_STOP,
                "exit_decile": ex.EXIT_DECILE,
            },
            "note": ("Rules, not predictions. Backtested over 2022-2026 the "
                     "policy did not beat buy-and-hold on mean return, but had "
                     "a higher median and win rate and capped losses earlier."),
        }
    except Exception as e:
        print(f"Exit review error: {e}")
        raise HTTPException(status_code=500, detail="Failed to review exits.")


# --- BUY THESIS ---
# Structured, not prose: named pillars with their own evidence, plus falsifiers
# the exit engine can test. Only the momentum pillar has out-of-sample evidence
# behind it, and the payload says so rather than leaving it to the reader.

@app.get("/api/thesis/{ticker}")
async def get_thesis(ticker: str, narrate: bool = False):
    engine = get_engine()
    try:
        t = th.build_thesis(engine, ticker.upper())
        if not t:
            return {"ticker": ticker.upper(), "available": False,
                    "message": "Not enough data to build a case for this asset."}

        # Reuse a stored narrative rather than paying for the model every view.
        with engine.connect() as c:
            row = c.execute(text(
                "SELECT narrative FROM thesis WHERE ticker=:t "
                "ORDER BY as_of DESC LIMIT 1"), {"t": ticker.upper()}).fetchone()
        narrative = row[0] if row else None
        if narrate and not narrative:
            narrative = th.narrate(t)
            th.store(engine, t, narrative)
        else:
            th.store(engine, t, None)

        t["as_of"] = str(t["as_of"])
        return {"ticker": ticker.upper(), "available": True,
                "thesis": t, "narrative": narrative}
    except Exception as e:
        print(f"Thesis error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail="Failed to build thesis.")


@app.get("/api/thesis/{ticker}/check")
async def check_thesis(ticker: str):
    """Has the stored case broken? This is what makes it monitorable."""
    try:
        res = th.check_falsifiers(get_engine(), ticker.upper())
        if not res:
            return {"ticker": ticker.upper(), "available": False}
        return {"available": True, **res}
    except Exception as e:
        print(f"Thesis check error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail="Failed to check thesis.")


# --- NEWS: COMPANY, SECTOR, WORLD ---
# Three separate streams, as the original spec asked for. Sector and world news
# are stored once and shared, not duplicated per ticker: one fetch of "crude oil
# price" serves every stock whose sector is sensitive to it.

@app.get("/api/news/{ticker}")
async def get_news_streams(ticker: str, limit: int = 5):
    try:
        return nf.for_ticker(get_engine(), ticker.upper(), limit)
    except Exception as e:
        print(f"News error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail="Failed to load news.")


# --- HEALTH ---
# First thing to curl when the tunnel or the Vercel deployment misbehaves: it
# says whether the API is up AND whether the database behind it is reachable.

@app.get("/api/health")
async def health():
    from datetime import datetime
    db_ok, latest, err = False, None, None
    try:
        with get_engine().connect() as c:
            latest = str(c.execute(text("SELECT MAX(date) FROM daily_stock_data")).scalar())
            db_ok = True
    except Exception as e:
        # Anyone can read this page, and a driver's message names the host and
        # user it failed on. The detail goes to the private log only.
        print(f"Health check failed: {e}")
        err = "database unreachable"
    return {
        "status": "ok" if db_ok else "degraded",
        "database": db_ok,
        "latest_bar": latest,
        "allowed_origins": ALLOWED_ORIGINS,
        "server_time": datetime.now().isoformat(timespec="seconds"),
        "error": err,
    }


# --- TODAY: the daily digest ---
# Quiet by default. The ranking is built on 12-month momentum and barely moves
# overnight, so a feed that manufactures an item every day would train you to
# ignore it. This speaks only when something actually changed.

@app.get("/api/today")
async def get_today(owner: bool = Depends(has_owner_key)):
    # Open to anyone, but the items about holdings are only built for the owner.
    try:
        return dg.build(get_engine(), include_holdings=owner)
    except Exception as e:
        print(f"Digest error: {e}")
        raise HTTPException(status_code=500, detail="Failed to build digest.")
