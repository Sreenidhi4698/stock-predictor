"""
Sector and world news — the two streams the original spec asked for and the
schema never had.

The design decision that matters
--------------------------------
Company news is keyed to a ticker. Sector and macro news are NOT: one fetch of
"Indian IT sector" serves every technology stock, and one fetch of "crude oil
price" serves every stock whose sector is sensitive to it. Duplicating those per
ticker would mean 500x the requests for the same articles.

So macro news is stored once per TOPIC, and topics carry a relevance map to
sectors. A stock then shows the world news that plausibly touches it, rather
than a generic global feed.

What this deliberately does NOT do
----------------------------------
It does not claim to know which way a macro story pushes a given stock. Knowing
that oil is in the news, and that oil matters to Energy, is defensible. Claiming
that today's oil headline is worth -0.4% to a specific refiner is not. Sentiment
is reported as tone, and relevance as relevance — no impact number is invented.

CLI
---
    py -3.13 news_feeds.py --sectors
    py -3.13 news_feeds.py --macro
    py -3.13 news_feeds.py --all
    py -3.13 news_feeds.py --for RELIANCE.NS
"""

import argparse
import os
import sys
import time
import urllib.parse as up
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime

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

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

REQUEST_DELAY = 1.2          # Google News is free; do not hammer it

# topic -> (label, search query, sectors it plausibly moves; empty = all)
MACRO_TOPICS = {
    "crude_oil": ("Crude oil", "crude oil price India refiners",
                  ["Energy", "Basic Materials", "Industrials", "Utilities",
                   "Consumer Cyclical"]),
    "rbi_policy": ("RBI policy", "RBI repo rate monetary policy India",
                   ["Financial Services", "Real Estate", "Consumer Cyclical",
                    "Industrials", "Utilities"]),
    "us_fed": ("US Federal Reserve", "US Federal Reserve interest rate decision",
               ["Financial Services", "Technology", "Basic Materials"]),
    "rupee_usd": ("Rupee / dollar", "rupee dollar exchange rate India",
                  ["Technology", "Energy", "Healthcare", "Basic Materials"]),
    "india_inflation": ("India inflation", "India inflation CPI WPI data",
                        ["Consumer Defensive", "Consumer Cyclical",
                         "Financial Services"]),
    "global_markets": ("Global markets", "global stock markets outlook", []),
    "geopolitics": ("Geopolitics", "geopolitical risk trade tariffs supply chain", []),
}


def get_engine():
    return create_engine(DB_URL)


SCHEMA_SECTOR = """
CREATE TABLE IF NOT EXISTS sector_news (
    id           BIGINT AUTO_INCREMENT PRIMARY KEY,
    sector       VARCHAR(128) NOT NULL,
    published_at DATETIME     NOT NULL,
    title        VARCHAR(600) NOT NULL,
    publisher    VARCHAR(200) NULL,
    url          VARCHAR(1000) NOT NULL,
    sentiment    DOUBLE       NULL,
    created_at   DATETIME     NOT NULL,
    UNIQUE KEY uq_sector_news (sector, url(300)),
    KEY idx_sector_time (sector, published_at)
) ENGINE=InnoDB;
"""

SCHEMA_MACRO = """
CREATE TABLE IF NOT EXISTS macro_news (
    id           BIGINT AUTO_INCREMENT PRIMARY KEY,
    topic        VARCHAR(64)  NOT NULL,
    published_at DATETIME     NOT NULL,
    title        VARCHAR(600) NOT NULL,
    publisher    VARCHAR(200) NULL,
    url          VARCHAR(1000) NOT NULL,
    sentiment    DOUBLE       NULL,
    created_at   DATETIME     NOT NULL,
    UNIQUE KEY uq_macro_news (topic, url(300)),
    KEY idx_topic_time (topic, published_at)
) ENGINE=InnoDB;
"""


def ensure_schema(engine):
    with engine.begin() as conn:
        conn.execute(text(SCHEMA_SECTOR))
        conn.execute(text(SCHEMA_MACRO))


# --- SENTIMENT (FinBERT, loaded lazily — it is a 400MB import) ---------------

_analyzer = None


def _sentiment(titles):
    """Score a batch of headlines. Returns 0.0 for everything if the model is
    unavailable, rather than failing the whole ingest for a nice-to-have."""
    global _analyzer
    if not titles:
        return []
    if _analyzer is None:
        try:
            import warnings
            warnings.filterwarnings("ignore")
            from transformers import pipeline
            print("   loading FinBERT...", flush=True)
            _analyzer = pipeline("sentiment-analysis", model="ProsusAI/finbert")
        except Exception as e:
            print(f"   sentiment unavailable ({e}); storing neutral")
            _analyzer = False
    if _analyzer is False:
        return [0.0] * len(titles)

    out = []
    for t in titles:
        try:
            r = _analyzer(t[:512])[0]
            score = float(r["score"])
            out.append(score if r["label"] == "positive"
                       else -score if r["label"] == "negative" else 0.0)
        except Exception:
            out.append(0.0)
    return out


# --- FETCH -------------------------------------------------------------------

def fetch_rss(query, limit=25):
    url = ("https://news.google.com/rss/search?q=" + up.quote(query)
           + "&hl=en-IN&gl=IN&ceid=IN:en")
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=20)
        if r.status_code != 200:
            return []
        root = ET.fromstring(r.content)
    except (requests.RequestException, ET.ParseError):
        return []

    items = []
    for it in root.findall(".//item")[:limit]:
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        if not title or not link:
            continue
        src = it.find("{*}source")
        pub = it.findtext("pubDate")
        try:
            when = parsedate_to_datetime(pub).replace(tzinfo=None) if pub else datetime.now()
        except (TypeError, ValueError):
            when = datetime.now()
        items.append({
            "title": title[:600],
            "url": link[:1000],
            "publisher": (src.text if src is not None else None),
            "published_at": when,
        })
    return items


# --- INGEST ------------------------------------------------------------------

_INS_SECTOR = text("""
    INSERT INTO sector_news (sector, published_at, title, publisher, url, sentiment, created_at)
    VALUES (:sector, :published_at, :title, :publisher, :url, :sentiment, :created_at)
    ON DUPLICATE KEY UPDATE sentiment=VALUES(sentiment), title=VALUES(title);
""")

_INS_MACRO = text("""
    INSERT INTO macro_news (topic, published_at, title, publisher, url, sentiment, created_at)
    VALUES (:topic, :published_at, :title, :publisher, :url, :sentiment, :created_at)
    ON DUPLICATE KEY UPDATE sentiment=VALUES(sentiment), title=VALUES(title);
""")


def known_sectors(engine):
    with engine.connect() as c:
        rows = c.execute(text(
            "SELECT DISTINCT sector FROM fundamentals "
            "WHERE sector IS NOT NULL AND sector <> '' ORDER BY sector")).fetchall()
    return [r[0] for r in rows]


def ingest_sectors(engine, limit=25):
    ensure_schema(engine)
    sectors = known_sectors(engine)
    if not sectors:
        print("[sector-news] No sectors known yet — run fundamentals.py first.")
        return 1
    print(f"[sector-news] {len(sectors)} sectors")
    total = 0
    for sec in sectors:
        items = fetch_rss(f"{sec} sector India stocks", limit)
        if items:
            scores = _sentiment([i["title"] for i in items])
            now = datetime.now()
            rows = [{**i, "sector": sec, "sentiment": s, "created_at": now}
                    for i, s in zip(items, scores)]
            with engine.begin() as conn:
                conn.execute(_INS_SECTOR, rows)
            total += len(rows)
        print(f"   {sec:<26} {len(items):>3} items", flush=True)
        time.sleep(REQUEST_DELAY)
    print(f"[sector-news] stored {total}")
    return 0


def ingest_macro(engine, limit=25):
    ensure_schema(engine)
    print(f"[world-news] {len(MACRO_TOPICS)} topics")
    total = 0
    for topic, (label, query, _sectors) in MACRO_TOPICS.items():
        items = fetch_rss(query, limit)
        if items:
            scores = _sentiment([i["title"] for i in items])
            now = datetime.now()
            rows = [{**i, "topic": topic, "sentiment": s, "created_at": now}
                    for i, s in zip(items, scores)]
            with engine.begin() as conn:
                conn.execute(_INS_MACRO, rows)
            total += len(rows)
        print(f"   {label:<22} {len(items):>3} items", flush=True)
        time.sleep(REQUEST_DELAY)
    print(f"[world-news] stored {total}")
    return 0


# --- READ: the three streams for one stock ----------------------------------

def topics_for_sector(sector):
    """Macro topics that plausibly touch this sector. Empty affects-list in the
    map means the topic is relevant to everything."""
    if not sector:
        return [t for t, (_l, _q, secs) in MACRO_TOPICS.items() if not secs]
    return [t for t, (_l, _q, secs) in MACRO_TOPICS.items()
            if not secs or sector in secs]


def for_ticker(engine, ticker, per_stream=5):
    ticker = ticker.upper()
    with engine.connect() as c:
        sector = c.execute(text(
            "SELECT sector FROM fundamentals WHERE ticker = :t"),
            {"t": ticker}).scalar()
        if not sector:
            sector = c.execute(text(
                "SELECT sector FROM ticker_registry WHERE ticker = :t"),
                {"t": ticker}).scalar()

        company = [dict(r) for r in c.execute(text("""
            SELECT title, publisher, url, article_sentiment AS sentiment, date AS published_at
              FROM stock_news WHERE ticker = :t
             ORDER BY date DESC LIMIT :n"""), {"t": ticker, "n": per_stream}).mappings()]

        sector_rows = []
        if sector:
            sector_rows = [dict(r) for r in c.execute(text("""
                SELECT title, publisher, url, sentiment, published_at
                  FROM sector_news WHERE sector = :s
                 ORDER BY published_at DESC LIMIT :n"""),
                {"s": sector, "n": per_stream}).mappings()]

        topics = topics_for_sector(sector)
        world = []
        if topics:
            rows = c.execute(text("""
                SELECT topic, title, publisher, url, sentiment, published_at
                  FROM macro_news WHERE topic IN :tp
                 ORDER BY published_at DESC LIMIT :n"""
                ).bindparams(__import__("sqlalchemy").bindparam("tp", expanding=True)),
                {"tp": topics, "n": per_stream * 2}).mappings()
            world = [{**dict(r), "topic_label": MACRO_TOPICS[r["topic"]][0]} for r in rows]

    return {
        "ticker": ticker, "sector": sector,
        "company": company, "sector_news": sector_rows, "world": world[:per_stream],
        "relevant_topics": [MACRO_TOPICS[t][0] for t in topics],
        "note": ("World news is matched to this stock by sector sensitivity, not "
                 "by a computed impact. Tone is reported; no price effect is claimed."),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sector and world news")
    ap.add_argument("--sectors", action="store_true")
    ap.add_argument("--macro", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--for", dest="ticker", type=str)
    args = ap.parse_args()

    eng = get_engine()
    rc = 0
    if args.all or args.sectors:
        rc |= ingest_sectors(eng, args.limit)
    if args.all or args.macro:
        rc |= ingest_macro(eng, args.limit)
    if args.ticker:
        d = for_ticker(eng, args.ticker)
        print(f"\n  {d['ticker']}  ·  {d['sector']}")
        for label, key in [("COMPANY", "company"), ("SECTOR", "sector_news"),
                           ("WORLD", "world")]:
            print(f"\n  {label}")
            if not d[key]:
                print("     (nothing stored)")
            for n in d[key]:
                s = n.get("sentiment")
                tag = f"{s:+.2f}" if s is not None else "  —  "
                topic = f"[{n['topic_label']}] " if n.get("topic_label") else ""
                print(f"     {tag}  {topic}{n['title'][:82]}")
        print(f"\n  relevant world topics: {', '.join(d['relevant_topics'])}\n")
    if not any([args.sectors, args.macro, args.all, args.ticker]):
        ap.print_help()
    sys.exit(rc)
