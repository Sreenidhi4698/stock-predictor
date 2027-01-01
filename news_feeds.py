"""
Company, sector and world news.

Company news is fetched for every stock every night. Sector and world news are
stored once and shared: one fetch of "crude oil" serves every stock oil moves.

Which world news a stock shows comes from world_links.py, which measures what
has actually moved it. Topics with no measured link to single stocks (interest
rates, the rupee, war) move the whole market, so every stock shows those.

Tone is reported as tone. No headline is given a price effect.

CLI
---
    py -3.13 news_feeds.py --companies
    py -3.13 news_feeds.py --sectors
    py -3.13 news_feeds.py --macro
    py -3.13 news_feeds.py --all          # sectors and macro
    py -3.13 news_feeds.py --for RELIANCE.NS
"""

import argparse
import random
import re
import sys
import time
import urllib.parse as up
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import requests
from sqlalchemy import bindparam, text
from sqlalchemy.exc import SQLAlchemyError

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import company_events as ce  # noqa: E402
import world_links as wl  # noqa: E402
from db import get_engine  # noqa: E402

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

REQUEST_DELAY = 1.2          # Google News is free; do not hammer it

# topic -> (label, search query, factor in world_links that decides which stocks
# it belongs to; None = the whole market). "when:3d" because without it Google
# ranks by relevance and happily returns last month.
MACRO_TOPICS = {
    "crude_oil": ("Oil", "crude oil price when:3d", "oil"),
    "metals": ("Metals", "copper aluminium price when:3d", "copper"),
    "gold": ("Gold", "gold price outlook when:3d", "gold"),
    "us_tech": ("US tech", "Nasdaq technology stocks when:3d", "nasdaq"),
    "natural_gas": ("Natural gas", "natural gas LNG price when:3d", "natgas"),
    "geopolitics": ("War and trade", "war OR sanctions OR tariffs markets oil supply when:3d", None),
    "rbi_policy": ("RBI policy", "RBI repo rate monetary policy India when:7d", None),
    "us_fed": ("US Federal Reserve", "US Federal Reserve interest rate decision when:3d", None),
    "rupee_usd": ("Rupee / dollar", "rupee dollar exchange rate India when:3d", None),
    "india_inflation": ("India inflation", "India inflation CPI WPI data when:14d", None),
    "global_markets": ("Global markets", "global stock markets when:2d", None),
}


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
    """Tone of each headline from -1 to +1, or None if the model is unavailable.

    None and not 0.0: a zero would be stored as "scored, and neutral".
    """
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
            print(f"   sentiment unavailable ({e}); storing none")
            _analyzer = False
    if _analyzer is False:
        return [None] * len(titles)
    try:
        # Similar lengths together, so short headlines are not padded to long ones.
        order = sorted(range(len(titles)), key=lambda i: len(titles[i]))
        scored = _analyzer([titles[i][:512] for i in order], batch_size=32)
    except Exception as e:
        print(f"   sentiment failed ({e}); storing none")
        return [None] * len(titles)
    sign = {"positive": 1.0, "negative": -1.0}
    out = [None] * len(titles)
    for i, r in zip(order, scored):
        out[i] = sign.get(r["label"], 0.0) * float(r["score"])
    return out


# --- FETCH -------------------------------------------------------------------

class Refused(Exception):
    """Google is turning us away, as opposed to having nothing to say."""


def fetch_rss(query, limit=25, strict=False):
    url = ("https://news.google.com/rss/search?q=" + up.quote(query)
           + "&hl=en-IN&gl=IN&ceid=IN:en")
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=20)
        if r.status_code != 200:
            raise Refused(r.status_code)
        root = ET.fromstring(r.content)
    except (requests.RequestException, ET.ParseError, Refused) as e:
        if strict:
            raise Refused(str(e)[:80]) from e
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


# --- COMPANY NEWS ------------------------------------------------------------

NEWS_DAYS = 4                 # reaches back over a weekend
MAX_PER_STOCK = 10
WORKERS = 3                   # 60 stocks in 12s when measured; Google is free
GIVE_UP_AFTER = 15            # refusals in a row

# Pages that exist for every stock every day and report nothing.
NOISE = re.compile(
    r"share price today|stock price today|share price live|price live|live nse|nse/bse"
    r"|option chain|price chart|stock price & chart|stock price, (news|quote)|quote (&|and) history"
    r"|stock forecast|price forecast|price target \d{4}|heatmap|latest shareholding"
    r"|(yearly|monthly|quarterly) results, |stockinvest\.us|- tracxn$|share price - upstox"
    r"|market cap [–-]|ipo price|fourweekmba|\(nyse:|\bpsx\b|holiday", re.I)

# First words that are one company's alone among our stocks, but in a headline
# are ordinary words ("Container" found a shipping line in Hong Kong) or a
# broker commenting on somebody else ("Motilal sees 17% upside").
COMMON_WORDS = set("""
    360 action amber anand angel anthem black blue brigade can central choice city clean
    coal computer container data dummy e emerald endurance engineers eternal exide federal
    fertilisers five force fractal garden general global gravita great hero home
    housing iifl india indian info international j jammu jupiter kalyan kotak krishna lemon
    life mangalore motilal multi national nuvama nippon oil ola one oracle page phoenix pi pine
    power premier prestige prime punjab rail rainbow schneider shipping shree solar
    star state steel sun supreme swan tech techno the transformers trident tube
    ultra union united uno urban waterways yes zen""".split())


def name_words(name):
    name = re.sub(r"\(.*?\)", " ", name.lower())
    words = re.sub(r"[^a-z0-9& ]", " ", name).split()
    while words and words[-1] in ("ltd", "limited"):
        words.pop()
    return words


def aliases(ticker, company_name, first_words):
    """Phrases that, in a headline, mean this company.

    A short symbol counts only in capitals: SCI is a company, sci-fi is not.
    """
    words, symbol = name_words(company_name or ""), ticker.removesuffix(".NS").lower()
    found = {" ".join(words)} if words else set()
    if len(words) >= 2:
        found.add(" ".join(words[:2]))
        if len(words[0]) >= 3 and first_words[words[0]] == 1 and words[0] not in COMMON_WORDS:
            found.add(words[0])
    symbol = re.sub(r"[^a-z0-9& ]", " ", symbol).strip()
    if len(symbol) >= 3 and symbol not in COMMON_WORDS:
        found.add(symbol if len(symbol) > 4 or symbol in found else symbol.upper())
    return {f for f in found if f}


def mentions(title, names):
    # " - Publisher" is cut off: every story from "Bajaj Broking" is not Bajaj.
    body = title.rsplit(" - ", 1)[0]
    body = " " + " ".join(re.sub(r"[^A-Za-z0-9& ]", " ", body).split()) + " "
    return any(f" {n} " in (body if n.isupper() else body.lower()) for n in names)


def company_query(ticker, company_name, days):
    # Not in quotes: nobody writes "Tata Power Co" or "Ajanta Pharmaceuticals",
    # and mentions() throws out whatever a loose search drags in.
    words, symbol = name_words(company_name or ticker), ticker.removesuffix(".NS")
    while len(words) > 2 and words[-1] in ("co", "company", "corp", "corporation"):
        words.pop()
    if words and not symbol.lower().startswith(words[0][:4]):
        words.append(f"OR {symbol}")             # Paytm is "One 97 Communications"
    return f"{' '.join(words)} share when:{days}d"


def fetch_company(ticker, company_name, first_words, days=NEWS_DAYS):
    names = aliases(ticker, company_name, first_words)
    oldest = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
    seen, out = set(), []
    for i in fetch_rss(company_query(ticker, company_name, days), 40, strict=True):
        key = i["title"].rsplit(" - ", 1)[0].lower()
        if (i["published_at"] < oldest or key in seen or NOISE.search(i["title"])
                or not mentions(i["title"], names)):
            continue
        seen.add(key)
        out.append({"ticker": ticker, "date": i["published_at"], "title": i["title"],
                    "url": i["url"], "publisher": (i["publisher"] or "Unknown")[:200]})
    return sorted(out, key=lambda a: a["date"], reverse=True)[:MAX_PER_STOCK]


def store_company(engine, articles):
    """Score and store only headlines not stored before.

    Matched on title, not url: Google rotates its redirect links, and matching
    on those once filled 84% of this table with duplicates.
    """
    if not articles:
        return 0
    with engine.connect() as c:
        known = {(t, title[:180].lower()) for t, title in c.execute(text(
            "SELECT ticker, title FROM stock_news WHERE date >= :s"),
            {"s": min(a["date"] for a in articles) - timedelta(days=1)})}
    fresh = [a for a in articles if (a["ticker"], a["title"][:180].lower()) not in known]
    if not fresh:
        return 0
    for a, s in zip(fresh, _sentiment([a["title"] for a in fresh])):
        a["sentiment"] = s
    with engine.begin() as c:
        for i in range(0, len(fresh), 500):
            c.execute(text("""
                INSERT IGNORE INTO stock_news
                    (date, ticker, title, url, publisher, article_sentiment)
                VALUES (:date, :ticker, :title, :url, :publisher, :sentiment)"""),
                fresh[i:i + 500])
    return len(fresh)


def ingest_companies(engine, only=None, days=NEWS_DAYS):
    """News for every active stock. Reports how many were really checked."""
    ce.ensure_schema(engine)
    with engine.connect() as c:
        stocks = c.execute(text("SELECT ticker, company_name FROM ticker_registry "
                                "WHERE is_active = 1")).fetchall()
    first_words = Counter(w[0] for w in (name_words(n or "") for _, n in stocks) if w)
    todo = [s for s in stocks if only is None or s[0] in only]
    # A different order each day, so if Google cuts us off it is not always the
    # same stocks that go without.
    random.Random(datetime.now().toordinal()).shuffle(todo)

    state = {"refused_in_a_row": 0}

    def one(stock):
        if state["refused_in_a_row"] >= GIVE_UP_AFTER:
            return None
        for attempt in range(2):
            try:
                found = fetch_company(*stock, first_words, days)
                state["refused_in_a_row"] = 0
                return found
            except Refused as e:
                state["refused_in_a_row"] += 1
                state["why"] = str(e)
                time.sleep(5 * (attempt + 1))
        return None

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(one, todo))
    checked = [r for r in results if r is not None]
    articles = [a for r in checked for a in r]
    new = store_company(engine, articles)
    with_news = sum(bool(r) for r in checked)
    print(f"[company-news] checked {len(checked)} of {len(todo)} stocks; "
          f"{with_news} had news; {new} new headlines"
          + (f". Refused: {state['why']}" if "why" in state else ""))
    if only is None:
        ce.record_check(engine, "company_news", len(checked),
                        f"of {len(todo)}; {with_news} had news; {new} new")
    return 0


# --- SECTOR AND WORLD --------------------------------------------------------

_INS_SECTOR = text("""
    INSERT INTO sector_news (sector, published_at, title, publisher, url, sentiment, created_at)
    VALUES (:sector, :published_at, :title, :publisher, :url, :sentiment, :created_at)
    ON DUPLICATE KEY UPDATE sentiment=COALESCE(VALUES(sentiment), sentiment), title=VALUES(title);
""")

_INS_MACRO = text("""
    INSERT INTO macro_news (topic, published_at, title, publisher, url, sentiment, created_at)
    VALUES (:topic, :published_at, :title, :publisher, :url, :sentiment, :created_at)
    ON DUPLICATE KEY UPDATE sentiment=COALESCE(VALUES(sentiment), sentiment), title=VALUES(title);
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
    for topic, (label, query, _factor) in MACRO_TOPICS.items():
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


# --- READ: the streams for one stock ----------------------------------------

def _or_empty(engine, read):
    """A table the nightly job has not created yet means no news, not an error."""
    try:
        with engine.connect() as c:
            return read(c)
    except SQLAlchemyError as e:
        print(f"news: {type(e).__name__}: {str(e)[:120]}")
        return []


def world_news(conn, topics, n):
    if not topics:
        return []
    rows = conn.execute(text("""
        SELECT topic, title, publisher, url, sentiment, published_at
          FROM macro_news WHERE topic IN :tp
         ORDER BY published_at DESC LIMIT :n"""
        ).bindparams(bindparam("tp", expanding=True)), {"tp": topics, "n": n}).mappings()
    return [{**dict(r), "topic_label": MACRO_TOPICS[r["topic"]][0]} for r in rows]


def company_news(conn, ticker, n):
    """Stored headlines that are about this company. Filtered here as well as on
    the way in, because rows from before 2027 were stored unfiltered."""
    rows = conn.execute(text("""
        SELECT title, publisher, url, article_sentiment AS sentiment, date AS published_at
          FROM stock_news WHERE ticker = :t
         ORDER BY date DESC LIMIT :n"""), {"t": ticker, "n": n * 8}).mappings()
    stocks = conn.execute(text("SELECT ticker, company_name FROM ticker_registry")).fetchall()
    first_words = Counter(w[0] for w in (name_words(name or "") for _, name in stocks) if w)
    names = aliases(ticker, dict(map(tuple, stocks)).get(ticker), first_words)
    kept = {}
    for r in rows:
        if mentions(r["title"], names) and not NOISE.search(r["title"]):
            kept.setdefault(r["title"].rsplit(" - ", 1)[0].lower(), dict(r))
    return list(kept.values())[:n]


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

        company = company_news(c, ticker, per_stream)

        sector_rows = []
        if sector:
            sector_rows = [dict(r) for r in c.execute(text("""
                SELECT title, publisher, url, sentiment, published_at
                  FROM sector_news WHERE sector = :s
                 ORDER BY published_at DESC LIMIT :n"""),
                {"s": sector, "n": per_stream}).mappings()]

    links = _or_empty(engine, lambda c: wl.for_ticker(c, ticker))
    filings = _or_empty(engine, lambda c: ce.recent_filings(c, ticker, per_stream))
    linked = {l["factor"] for l in links}
    own = [t for t, (_l, _q, f) in MACRO_TOPICS.items() if f in linked]
    market = [t for t, (_l, _q, f) in MACRO_TOPICS.items() if f is None]
    # What moves this stock first, then what moves everything.
    with engine.connect() as c:
        first = world_news(c, own, max(1, per_stream // 2)) if own else []
        world = first + world_news(c, market, per_stream - len(first))

    return {
        "ticker": ticker, "sector": sector,
        "company": company, "filings": filings, "sector_news": sector_rows,
        "world": world, "links": links,
        "relevant_topics": [MACRO_TOPICS[t][0] for t in own + market],
        "note": ("Topics that have measurably moved this stock come first, then "
                 "news that moves the whole market. Tone is the mood of the "
                 "headline, not a price forecast."),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Company, sector and world news")
    ap.add_argument("--companies", action="store_true")
    ap.add_argument("--sectors", action="store_true")
    ap.add_argument("--macro", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--for", dest="ticker", type=str)
    args = ap.parse_args()

    eng = get_engine()
    rc = 0
    if args.companies:
        rc |= ingest_companies(eng)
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
    if not any([args.companies, args.sectors, args.macro, args.all, args.ticker]):
        ap.print_help()
    sys.exit(rc)
