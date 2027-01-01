import pandas as pd
import requests
import time
import numpy as np
from datetime import datetime, timedelta, timezone
from gnews import GNews
from sqlalchemy import create_engine, text

from db import get_engine  # connection resolved in one place

# Import HuggingFace Transformers for Deep NLP
import warnings
warnings.filterwarnings('ignore') # Suppress verbose AI model warnings

# NSE trades 09:15-15:30 IST. Yahoo publishes a bar for the session in progress,
# so a job running during market hours writes a partial close that features and
# the ranking then treat as final. Ingest must refuse the current session until
# it has actually finished and settled.
IST = timezone(timedelta(hours=5, minutes=30))
SETTLE_HOUR_IST = 16          # close + a margin for the data to settle


def drop_unsettled_session(df, date_col="date"):
    """Remove today's bar while the current NSE session is unfinished."""
    now = datetime.now(IST)
    if now.hour >= SETTLE_HOUR_IST:
        return df                                  # today's session has settled
    today = now.strftime("%Y-%m-%d")
    before = len(df)
    df = df[df[date_col] != today]
    if len(df) < before:
        print(f"   (skipped {before - len(df)} in-progress bar for {today})")
    return df




# Initialize FinBERT AI Model Pipeline (Will download ~400MB on first run)
_sentiment_analyzer = None


def get_sentiment_analyzer():
    """FinBERT, loaded on first use rather than at import.

    This used to run at module scope, so merely importing ingest.py pulled in
    transformers and torch and downloaded ~400MB of weights — even for a run
    that fetches no news at all, and even for `--repair`, which only touches
    prices. On CI that is a multi-GB install and a long download on every job.

    Returns None if the model cannot be loaded, and callers fall back to
    neutral sentiment. A missing sentiment score is a degraded nice-to-have;
    it is not worth failing an ingest over, particularly for a feature that is
    non-zero on 0.71% of rows and carries no measured predictive weight.
    """
    global _sentiment_analyzer
    if _sentiment_analyzer is None:
        try:
            from transformers import pipeline
            print("🧠 Loading FinBERT Deep NLP Engine...")
            _sentiment_analyzer = pipeline("sentiment-analysis",
                                           model="ProsusAI/finbert")
        except Exception as e:
            print(f"⚠️ FinBERT unavailable ({e}); storing neutral sentiment.")
            _sentiment_analyzer = False
    return _sentiment_analyzer or None

def get_active_tickers(engine):
    query = "SELECT ticker FROM ticker_registry WHERE is_active = 1"
    with engine.connect() as conn:
        result = conn.execute(text(query)).fetchall()
    return [row[0] for row in result]

def fetch_company_profile(ticker):
    """Look up name, sector and industry.

    Yahoo now gates quoteSummary behind a crumb: the old bare request returned
    401, and this function silently fell back to "General Market" for every
    ticker registered after the gate appeared. Reuses the authenticated session
    in fundamentals.py rather than keeping a second copy of the crumb dance.
    """
    print(f"🔍 Profile lookup: {ticker}...")
    try:
        from fundamentals import YahooSession
        data = YahooSession().quote_summary(ticker)
        if data:
            profile = data.get("assetProfile", {}) or {}
            price = data.get("price", {}) or {}
            name = price.get("longName") or price.get("shortName") or ticker
            return (name,
                    profile.get("sector") or "General Market",
                    profile.get("industry") or "Diversified Asset")
    except Exception as e:
        print(f"   profile lookup failed for {ticker}: {e}")
    return ticker, "General Market", "Diversified Asset"


def compute_finbert_batch(texts):
    """Score a list of headlines in one pass.

    Measured cost of the old per-article loop was 6.1s for ten articles, which
    over 503 tickers was 51 of the 75 minute ingest — the single largest item.
    Transformers batches internally, so handing it the whole list at once is
    several times faster than calling it ten times.
    """
    if not texts:
        return []
    analyzer = get_sentiment_analyzer()
    if analyzer is None:
        return [0.0] * len(texts)
    try:
        results = analyzer([t[:512] for t in texts], batch_size=16)
    except Exception:
        return [0.0] * len(texts)
    out = []
    for r in results:
        score = float(r.get("score", 0.0))
        label = r.get("label", "neutral")
        out.append(score if label == "positive"
                   else -score if label == "negative" else 0.0)
    return out


def compute_finbert_sentiment(title, description):
    """
    Passes text through the ProsusAI/finbert Deep Learning model.
    Returns: -1.0 to 1.0 based on neural network classification.
    """
    text_content = f"{str(title)}. {str(description)}"
    # FinBERT has a 512 token limit, so we safely truncate
    text_content = text_content[:512] 
    
    analyzer = get_sentiment_analyzer()
    if analyzer is None:
        return 0.0
    try:
        result = analyzer(text_content)[0]
        label = result['label']
        score = result['score'] # Confidence score (0.0 to 1.0)
        
        if label == 'positive':
            return float(score)
        elif label == 'negative':
            return float(-score)
        else:
            return 0.0 # Neutral
    except Exception as e:
        return 0.0

def ingest_macro_data(engine):
    print("🌍 Syncing Macroeconomic Data (^NSEI, USD/INR)...")
    macro_symbols = {"^NSEI": "nifty_close", "INR=X": "usd_inr"}
    macro_df = pd.DataFrame()
    
    for sym, col_name in macro_symbols.items():
        url = f"https://query2.finance.yahoo.com/v8/finance/chart/{sym}"
        params = {'range': '5y', 'interval': '1d'}
        headers = {'User-Agent': 'Mozilla/5.0'}
        try:
            response = requests.get(url, params=params, headers=headers, timeout=10)
            data = response.json()['chart']['result'][0]
            # REMOVED .dt here because timestamps are already a DatetimeIndex
            df = pd.DataFrame({
                'date': pd.to_datetime(data['timestamp'], unit='s').strftime('%Y-%m-%d'),
                col_name: data['indicators']['quote'][0]['close']
            })
            df.dropna(inplace=True)
            df = drop_unsettled_session(df)
            if macro_df.empty: macro_df = df
            else: macro_df = pd.merge(macro_df, df, on='date', how='outer')
        except Exception as e:
            print(f"⚠️ Failed to fetch macro {sym}: {e}")

    if not macro_df.empty:
        macro_df.sort_values('date', inplace=True)
        macro_df.ffill(inplace=True)
        macro_df = macro_df.replace({np.nan: None})
        upsert_query = text("""
            INSERT INTO macro_data (date, nifty_close, usd_inr)
            VALUES (:date, :nifty_close, :usd_inr)
            ON DUPLICATE KEY UPDATE nifty_close=VALUES(nifty_close), usd_inr=VALUES(usd_inr);
        """)
        with engine.begin() as conn:
            conn.execute(upsert_query, macro_df.to_dict(orient='records'))

# How much history to re-request for a given gap since the last stored bar.
# Yahoo only accepts these fixed range tokens, so the gap is mapped onto the
# smallest one that certainly covers it, with room to spare.
_RANGE_FOR_GAP = [(20, "1mo"), (80, "3mo"), (300, "1y"), (700, "2y")]

# Days of already-stored history to re-fetch and rewrite anyway. Yahoo restates
# recent bars -- a close can be corrected a day or two later, and the unsettled
# session guard means a bar may be skipped on one run and valid on the next.
PRICE_OVERLAP_DAYS = 7


# A stored close this far from Yahoo's for the same day means Yahoo has put the
# whole history on a new scale, which is what it does after a split or bonus.
RESTATED_TOLERANCE = 0.01

# One-day moves beyond this are checked against NSE before being believed.
SUSPECT_MOVE = 0.20

PRICE_COLS = ['open', 'high', 'low', 'close']


def recent_closes(engine, ticker, n=30):
    """The last n stored closes, newest first, as {date: close}."""
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT date, close FROM daily_stock_data WHERE ticker = :t "
                 "ORDER BY date DESC LIMIT :n"), {"t": ticker, "n": n}).fetchall()
    return {r[0]: float(r[1]) for r in rows}


def history_was_restated(stored, df):
    """Has Yahoo rescaled this ticker's past since we stored it?

    Looks at the oldest day both sides have. A restatement rewrites everything
    before the ex-date, so that day must disagree; a correction to one recent
    bar leaves it alone.
    """
    fetched = dict(zip(df['date'], df['close']))
    common = [d for d in stored if d.strftime('%Y-%m-%d') in fetched]
    if not common:
        return False
    oldest = min(common)
    ratio = stored[oldest] / float(fetched[oldest.strftime('%Y-%m-%d')])
    return abs(ratio - 1) > RESTATED_TOLERANCE


_NSE_DAYS = {}


def nse_day_return(ticker, day):
    """The exchange's own close-to-close return for one day, or None."""
    import bhavcopy
    if day not in _NSE_DAYS:
        frame, _ = bhavcopy.fetch_day(bhavcopy._session(),
                                      datetime.strptime(day, '%Y-%m-%d').date())
        _NSE_DAYS[day] = None if frame is None else frame.set_index('symbol')
    frame = _NSE_DAYS[day]
    symbol = ticker.removesuffix('.NS')
    if frame is None or symbol not in frame.index:
        return None
    row = frame.loc[symbol]
    if not row['prev_close'] or not row['close_price']:
        return None
    return float(row['close_price']) / float(row['prev_close']) - 1


def repair_partial_adjustment(df, ticker, lookup=nse_day_return):
    """Remove jumps that are in Yahoo's history but never happened.

    Yahoo sometimes applies a split only back to an arbitrary date, leaving a
    false crash there (TRENT, 1 Jan 2026: -33% on a day it barely moved). When
    NSE shows a much smaller move that day, scale everything earlier to match.
    Real crashes agree with NSE and are left exactly as they are.
    """
    df = df.sort_values('date').reset_index(drop=True)
    moves = df['close'].astype(float).pct_change()
    for i in moves.index[moves.abs() > SUSPECT_MOVE]:
        true = lookup(ticker, df.loc[i, 'date'])
        if true is None or abs(true) >= abs(moves[i]) or abs(true - moves[i]) < 0.05:
            continue
        factor = (1 + moves[i]) / (1 + true)
        df.loc[:i - 1, PRICE_COLS] = df.loc[:i - 1, PRICE_COLS].astype(float) * factor
        print(f"   false {moves[i]:+.0%} jump on {df.loc[i, 'date']} removed "
              f"(NSE: {true:+.1%}).")
    return df


def _range_for(last_bar):
    """Yahoo range token covering everything since last_bar."""
    if last_bar is None:
        return "5y"                      # first sight of this ticker: full history
    gap = (datetime.now().date() - last_bar).days
    for limit, token in _RANGE_FOR_GAP:
        if gap <= limit:
            return token
    return "5y"


def rescale_older_rows(conn, ticker, df):
    """Put rows older than the fetched window on the same scale as it.

    Yahoo's "5y" starts five years before today, so a ticker followed for longer
    has older rows a replacement would not reach. Left alone they would sit on
    the old scale and move the false crash to the start of the window.
    """
    first = df.sort_values('date').iloc[0]
    held = conn.execute(text("SELECT close FROM daily_stock_data "
                             "WHERE ticker = :t AND date = :d"),
                        {"t": ticker, "d": first['date']}).scalar()
    if not held:
        return
    factor = float(first['close']) / float(held)
    if abs(factor - 1) > RESTATED_TOLERANCE:
        conn.execute(text("UPDATE daily_stock_data SET open = open * :f, high = high * :f, "
                          "low = low * :f, close = close * :f "
                          "WHERE ticker = :t AND date < :d"),
                     {"f": factor, "t": ticker, "d": first['date']})


def fetch_bars(ticker, rng):
    """Settled daily bars from Yahoo, or None if it has nothing."""
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {'range': rng, 'interval': '1d', 'includePrePost': 'false', 'events': 'div,splits'}
    response = requests.get(url, params=params, headers={'User-Agent': 'Mozilla/5.0'}, timeout=15)
    if response.status_code != 200:
        return None
    chart_result = response.json()['chart']['result'][0]
    quote = chart_result['indicators']['quote'][0]
    df = pd.DataFrame({'timestamp': chart_result['timestamp'],
                       **{c: quote[c] for c in PRICE_COLS + ['volume']}})
    df['date'] = pd.to_datetime(df['timestamp'], unit='s').dt.strftime('%Y-%m-%d')
    df['ticker'] = ticker
    df.dropna(subset=['open', 'close', 'volume'], inplace=True)
    return drop_unsettled_session(df)


def ingest_prices(ticker, engine, full=False):
    """Fetch prices and store the rows that are actually new.

    This used to request range='5y' and upsert all ~1,250 bars every night for
    every ticker. The download was cheap, so on a local database the waste was
    invisible; against a metered one it is roughly 1.25M row-writes a night for
    nothing. Now the window is sized to the gap since the last stored bar, and
    only that gap plus a short overlap is written.

    The exception is a split. Yahoo then rescales the ticker's entire past, and
    writing only the last week would leave a false crash where the old scale
    meets the new one. That happened to TECHM, CHOICEIN and BOSCHLTD between
    Nov and Dec 2026. So the stored closes are compared with the fetched ones,
    and a disagreement replaces the whole history.
    """
    stored = {} if full else recent_closes(engine, ticker)
    last_bar = max(stored) if stored else None
    rng = "5y" if full else _range_for(last_bar)
    if last_bar is None:
        print(f"📈 Fetching full {rng} price history for {ticker}...")
    else:
        print(f"📈 Syncing {ticker} from {last_bar} (range={rng})...")
    try:
        df = fetch_bars(ticker, rng)
        if df is None or df.empty:
            return

        replace_history = last_bar is None
        if stored and history_was_restated(stored, df):
            print(f"   {ticker}: Yahoo rescaled its past prices (split or bonus). "
                  f"Replacing the full history.")
            df = fetch_bars(ticker, "5y")
            if df is None or df.empty:
                return
            replace_history, last_bar = True, None
        if replace_history:
            df = repair_partial_adjustment(df, ticker)

        # Keep only what can actually have changed: anything after the last
        # stored bar, less a few days of overlap so restatements still land.
        if last_bar is not None:
            cutoff = (last_bar - timedelta(days=PRICE_OVERLAP_DAYS)).strftime('%Y-%m-%d')
            df = df[df['date'] > cutoff]
            if df.empty:
                print(f"   -> already current through {last_bar}.")
                return
        
        upsert_query = text("""
            INSERT INTO daily_stock_data (date, ticker, open, high, low, close, volume)
            VALUES (:date, :ticker, :open, :high, :low, :close, :volume)
            ON DUPLICATE KEY UPDATE
                open=VALUES(open), high=VALUES(high), low=VALUES(low), close=VALUES(close), volume=VALUES(volume);
        """)
        
        with engine.begin() as conn:
            if replace_history:
                rescale_older_rows(conn, ticker, df)
            conn.execute(upsert_query, df[['date', 'ticker', 'open', 'high', 'low', 'close', 'volume']].to_dict(orient='records'))
            if full or (replace_history and stored):
                # Averages computed on the old scale are wrong too. features.py
                # treats a ticker with no nifty_close as never processed and
                # recomputes all of it.
                conn.execute(text("UPDATE daily_stock_data SET nifty_close = NULL "
                                  "WHERE ticker = :t"), {"t": ticker})
    except Exception as e:
        print(f"❌ Price ingestion failed for {ticker}: {e}")

def ingest_news(ticker, engine):
    """Fetch and score headlines.

    Deduplication is on (ticker, date, title), NOT url: Google News rotates its
    redirect URLs between fetches, so a url-keyed upsert never matched and every
    nightly run re-inserted the entire feed. That left 84% of stock_news as
    duplicates and made daily_sentiment_score a weighted average of how many
    times an article happened to be re-scraped.
    """
    print(f"📰 Scraping live financial news & running FinBERT for {ticker}...")
    try:
        google_news = GNews(language='en', max_results=10)
        news_items = google_news.get_news(f"{ticker.replace('.NS', '')} stock OR share")
        if not news_items: return
        
        blobs = [f"{i.get('title','')}. {i.get('description','')}"
                 for i in news_items]
        scores = compute_finbert_batch(blobs)

        records = []
        for item, sentiment in zip(news_items, scores):
            title = item.get('title', '')
            description = item.get('description', '')

            # --- NEW: ADD URL TRUNCATION SAFETY CHECK ---
            url = item.get('url', '')
            if len(url) > 2000:  # Assuming you altered the table to TEXT, 2000 is a safe maximum for web URLs
                url = url[:2000]
            
            records.append({
                "date": pd.to_datetime(item['published date']).strftime('%Y-%m-%d %H:%M:%S'),
                "ticker": ticker,
                "title": title,
                "description": description,
                "url": item.get('url', ''),
                "publisher": item.get('publisher', {}).get('title', 'Unknown Source'),
                "article_sentiment": float(sentiment)
            })
            
        upsert_query = text("""
            INSERT INTO stock_news (date, ticker, title, description, url, publisher, article_sentiment)
            VALUES (:date, :ticker, :title, :description, :url, :publisher, :article_sentiment)
            ON DUPLICATE KEY UPDATE
                description=VALUES(description), url=VALUES(url),
                article_sentiment=VALUES(article_sentiment);
        """)
        
        with engine.begin() as conn:
            conn.execute(upsert_query, records)
        print(f"   -> Processed {len(records)} articles via FinBERT.")
    except Exception as e:
        print(f"⚠️ News mapping failed for {ticker}: {e}")

def repair_missing_bars(engine, max_passes=3, delay=1.0):
    """Re-fetch tickers whose latest bar lags the rest of the market.

    Why this exists
    ---------------
    Yahoo settles the previous session's bar gradually. The nightly job starts
    at 08:30 and walks the registry alphabetically for ~75 minutes, so the names
    processed first are asked for a bar that has not settled yet and come back
    with a null close, which ingest_prices correctly drops. Observed 4-5 Sep
    2026: the first ~181 tickers alphabetically (3MINDIA, AADHARHFC, AARTIIND,
    ABB...) had no bar for the latest session while everything after did.

    Coverage then sits around 64%, verify refuses to rank on a two-thirds
    universe, and the pipeline stops — for four consecutive days, in that case.

    The data is not lost, only early. By the time the main loop finishes the
    session has settled, so simply asking again fixes it. This runs after the
    main pass and only touches the stragglers, so it costs seconds rather than
    another full sweep.
    """
    for attempt in range(1, max_passes + 1):
        with engine.connect() as conn:
            market_latest = conn.execute(text(
                "SELECT MAX(date) FROM daily_stock_data")).scalar()
            if not market_latest:
                return 0
            # Only chase tickers that are demonstrably alive — they traded within
            # the last fortnight — so delisted and suspended names are not retried
            # forever.
            missing = [r[0] for r in conn.execute(text("""
                SELECT r.ticker FROM ticker_registry r
                 WHERE r.is_active = 1
                   AND EXISTS (SELECT 1 FROM daily_stock_data d
                                WHERE d.ticker = r.ticker
                                  AND d.date >= DATE_SUB(:d, INTERVAL 14 DAY)
                                  AND d.close IS NOT NULL)
                   AND NOT EXISTS (SELECT 1 FROM daily_stock_data d2
                                    WHERE d2.ticker = r.ticker AND d2.date = :d
                                      AND d2.close IS NOT NULL)
                 ORDER BY r.ticker
            """), {"d": market_latest}).fetchall()]

        if not missing:
            print(f"🔧 Repair: every live ticker has a bar for {market_latest}.")
            return 0

        print(f"🔧 Repair pass {attempt}: {len(missing)} tickers missing "
              f"{market_latest}; re-fetching...", flush=True)
        for i, t in enumerate(missing, 1):
            ingest_prices(t, engine)
            if i % 50 == 0:
                print(f"   {i}/{len(missing)}", flush=True)
            time.sleep(delay)

        with engine.connect() as conn:
            still = conn.execute(text("""
                SELECT COUNT(*) FROM ticker_registry r
                 WHERE r.is_active = 1
                   AND NOT EXISTS (SELECT 1 FROM daily_stock_data d
                                    WHERE d.ticker = r.ticker AND d.date = :d
                                      AND d.close IS NOT NULL)
            """), {"d": market_latest}).scalar()
        print(f"   after pass {attempt}: {still} still without a {market_latest} bar")
        if still <= len(missing) * 0.1:      # converged; the rest are genuinely absent
            return still
    return still


def select_news_targets(engine, tickers, slice_of=7):
    """Decide which tickers get a fresh news pull tonight.

    Measured: the GNews fetch is 5.55s per ticker against 0.17s for FinBERT and
    0.6s for prices. Pulling news for all 503 names nightly therefore cost ~46
    of the 75 minute ingest — for a feature that is non-zero on 0.71% of rows
    and carries no measured predictive weight, and that anyone only ever READS
    for the one ticker they happen to open.

    So news is prioritised rather than blanket-refreshed:
      * everything currently held           — the exit engine reads these
      * the top 50 by rank                  — what the screener shows first
      * a rotating 1/7 slice                — everything else stays under a
                                              week old
    A ticker opened in the UI triggers the JIT path, which fetches its news on
    demand regardless of this schedule.
    """
    from datetime import date
    priority, reasons = set(), {}

    with engine.connect() as conn:
        for t in conn.execute(text(
                "SELECT DISTINCT ticker FROM portfolio_transactions")).fetchall():
            priority.add(t[0]); reasons[t[0]] = "held"
        for t in conn.execute(text(
                "SELECT ticker FROM stock_rankings WHERE horizon_days = 30 "
                "AND as_of = (SELECT MAX(as_of) FROM stock_rankings) "
                "ORDER BY rank_pos LIMIT 50")).fetchall():
            priority.setdefault(t[0], None) if False else priority.add(t[0])
            reasons.setdefault(t[0], "top-ranked")

    # Deterministic rotation: which slice depends only on the day, so every
    # ticker comes round on a fixed cycle rather than at random.
    today_slice = date.today().toordinal() % slice_of
    rotating = {t for i, t in enumerate(sorted(tickers)) if i % slice_of == today_slice}
    for t in rotating:
        reasons.setdefault(t, "rotation")

    targets = (priority | rotating) & set(tickers)
    held = sum(1 for t in targets if reasons.get(t) == "held")
    print(f"📰 News tonight: {len(targets)} of {len(tickers)} tickers "
          f"({held} held, top-50 ranked, 1/{slice_of} rotation).")
    return targets


def process_single_ticker(ticker, engine, with_news=True):
    with engine.connect() as conn:
        exists = conn.execute(text("SELECT 1 FROM ticker_registry WHERE ticker=:t"), {"t": ticker}).fetchone()
    
    if not exists:
        company_name, sector, industry = fetch_company_profile(ticker)
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO ticker_registry (ticker, company_name, sector, industry, is_active) VALUES (:t, :c, :s, :i, 1)"), 
                         {"t": ticker, "c": company_name, "s": sector, "i": industry})
        print(f"✅ Registered {company_name} [{sector}]")
        
    ingest_prices(ticker, engine)
    if with_news:
        ingest_news(ticker, engine)
    
    with engine.begin() as conn:
        conn.execute(text("UPDATE ticker_registry SET last_ingested_at = :now WHERE ticker = :ticker"), 
                     {"now": datetime.now(), "ticker": ticker})

if __name__ == "__main__":
    engine = get_engine()
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ticker', type=str)
    parser.add_argument('--repair', action='store_true',
                        help="only re-fetch tickers missing the latest bar")
    parser.add_argument('--full', action='store_true',
                        help="Re-fetch five years rather than only the gap "
                             "since the last stored bar.")
    args = parser.parse_args()

    if args.repair:
        repair_missing_bars(engine)
        raise SystemExit(0)
    
    # ALWAYS pull global macro data on every run
    ingest_macro_data(engine)
    
    if args.ticker:
        ticker = args.ticker.upper().strip()
        print(f"⚡ JIT On-Demand Mode Engaged for: {ticker}")
        process_single_ticker(ticker, engine)
    else:
        print("🚀 System executing bulk registry processing...")
        all_tickers = get_active_tickers(engine)
        news_targets = select_news_targets(engine, all_tickers)

        for ticker in all_tickers:
            wants_news = ticker in news_targets
            print(f"\n--- Ingesting: {ticker}{' +news' if wants_news else ''} ---")
            process_single_ticker(ticker, engine, with_news=wants_news)
            # Throttle in proportion to what was actually requested. A
            # price-only ticker is one cheap Yahoo call and does not warrant
            # the same pause as one that also scraped Google News.
            time.sleep(1.0 if wants_news else 0.3)

        # The session settles while this loop runs, so the names processed first
        # were asked too early. Ask again for just those.
        repair_missing_bars(engine)
        
    print("\n🏁 Raw Data Processing Complete!")