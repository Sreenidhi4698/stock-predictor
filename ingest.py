import pandas as pd
import requests
import time
import numpy as np
from datetime import datetime, timedelta, timezone
from gnews import GNews
from sqlalchemy import create_engine, text

# Import HuggingFace Transformers for Deep NLP
from transformers import pipeline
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


def get_engine():
    return create_engine("mysql+pymysql://root:admin@localhost:3306/market_data")

# Initialize FinBERT AI Model Pipeline (Will download ~400MB on first run)
print("🧠 Loading FinBERT Deep NLP Engine...")
sentiment_analyzer = pipeline("sentiment-analysis", model="ProsusAI/finbert")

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


def compute_finbert_sentiment(title, description):
    """
    Passes text through the ProsusAI/finbert Deep Learning model.
    Returns: -1.0 to 1.0 based on neural network classification.
    """
    text_content = f"{str(title)}. {str(description)}"
    # FinBERT has a 512 token limit, so we safely truncate
    text_content = text_content[:512] 
    
    try:
        result = sentiment_analyzer(text_content)[0]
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

def ingest_prices(ticker, engine):
    print(f"📈 Syncing 5-year historical price index for {ticker}...")
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {'range': '5y', 'interval': '1d', 'includePrePost': 'false', 'events': 'div,splits'}
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    try:
        response = requests.get(url, params=params, headers=headers, timeout=15)
        if response.status_code != 200: return
        
        chart_result = response.json()['chart']['result'][0]
        df = pd.DataFrame({
            'timestamp': chart_result['timestamp'],
            'open': chart_result['indicators']['quote'][0]['open'],
            'high': chart_result['indicators']['quote'][0]['high'],
            'low': chart_result['indicators']['quote'][0]['low'],
            'close': chart_result['indicators']['quote'][0]['close'],
            'volume': chart_result['indicators']['quote'][0]['volume']
        })
        
        df['date'] = pd.to_datetime(df['timestamp'], unit='s').dt.strftime('%Y-%m-%d')
        df['ticker'] = ticker
        df.dropna(subset=['open', 'close', 'volume'], inplace=True)
        df = drop_unsettled_session(df)
        if df.empty:
            return
        
        upsert_query = text("""
            INSERT INTO daily_stock_data (date, ticker, open, high, low, close, volume)
            VALUES (:date, :ticker, :open, :high, :low, :close, :volume)
            ON DUPLICATE KEY UPDATE
                open=VALUES(open), high=VALUES(high), low=VALUES(low), close=VALUES(close), volume=VALUES(volume);
        """)
        
        with engine.begin() as conn:
            conn.execute(upsert_query, df[['date', 'ticker', 'open', 'high', 'low', 'close', 'volume']].to_dict(orient='records'))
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
        
        records = []
        for item in news_items:
            title = item.get('title', '')
            description = item.get('description', '')
            
            # --- USE DEEP NLP HERE ---
            sentiment = compute_finbert_sentiment(title, description)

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

def process_single_ticker(ticker, engine):
    with engine.connect() as conn:
        exists = conn.execute(text("SELECT 1 FROM ticker_registry WHERE ticker=:t"), {"t": ticker}).fetchone()
    
    if not exists:
        company_name, sector, industry = fetch_company_profile(ticker)
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO ticker_registry (ticker, company_name, sector, industry, is_active) VALUES (:t, :c, :s, :i, 1)"), 
                         {"t": ticker, "c": company_name, "s": sector, "i": industry})
        print(f"✅ Registered {company_name} [{sector}]")
        
    ingest_prices(ticker, engine)
    ingest_news(ticker, engine)
    
    with engine.begin() as conn:
        conn.execute(text("UPDATE ticker_registry SET last_ingested_at = :now WHERE ticker = :ticker"), 
                     {"now": datetime.now(), "ticker": ticker})

if __name__ == "__main__":
    engine = get_engine()
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ticker', type=str)
    args = parser.parse_args()
    
    # ALWAYS pull global macro data on every run
    ingest_macro_data(engine)
    
    if args.ticker:
        ticker = args.ticker.upper().strip()
        print(f"⚡ JIT On-Demand Mode Engaged for: {ticker}")
        process_single_ticker(ticker, engine)
    else:
        print("🚀 System executing bulk registry processing...")
        for ticker in get_active_tickers(engine):
            print(f"\n--- Ingesting: {ticker} ---")
            process_single_ticker(ticker, engine)
            time.sleep(3)
            
    print("\n🏁 Raw Data Processing Complete!")