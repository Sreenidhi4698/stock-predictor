"""
Fundamentals ingestion (valuation, profitability, growth, leverage).

Why this file exists
--------------------
Nothing in the schema held a P/E, a margin or a debt ratio, so the "why should I
buy this" panel had no evidence to stand on. Yahoo already serves all of it from
the same quoteSummary endpoint the profile lookup uses — it just needs more
modules, and now an auth crumb.

The crumb
---------
Yahoo gates quoteSummary: a bare request returns 401. `fetch_company_profile` in
ingest.py has been hitting that 401 and silently falling back to
"General Market" / "Diversified Asset" for every ticker registered since the gate
appeared. The fix is a session that collects a cookie from fc.yahoo.com and a
crumb from /v1/test/getcrumb, then passes the crumb on every call.

CLI
---
    py -3.13 fundamentals.py --all
    py -3.13 fundamentals.py --ticker RELIANCE.NS
    py -3.13 fundamentals.py --stale 7        # only refresh rows older than 7d
"""

import argparse
import os
import sys
import time
from datetime import datetime, timedelta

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

MODULES = "assetProfile,price,summaryDetail,defaultKeyStatistics,financialData"

# Yahoo is unofficial and rate limits. This is slow on purpose.
REQUEST_DELAY = 0.4


def get_engine():
    return create_engine(DB_URL)


SCHEMA = """
CREATE TABLE IF NOT EXISTS fundamentals (
    ticker            VARCHAR(32)  NOT NULL PRIMARY KEY,
    company_name      VARCHAR(255) NULL,
    sector            VARCHAR(128) NULL,
    industry          VARCHAR(128) NULL,
    market_cap        DOUBLE       NULL,
    enterprise_value  DOUBLE       NULL,
    trailing_pe       DOUBLE       NULL,
    forward_pe        DOUBLE       NULL,
    price_to_book     DOUBLE       NULL,
    peg_ratio         DOUBLE       NULL,
    return_on_equity  DOUBLE       NULL,
    return_on_assets  DOUBLE       NULL,
    profit_margin     DOUBLE       NULL,
    operating_margin  DOUBLE       NULL,
    gross_margin      DOUBLE       NULL,
    revenue_growth    DOUBLE       NULL,
    earnings_growth   DOUBLE       NULL,
    debt_to_equity    DOUBLE       NULL,
    current_ratio     DOUBLE       NULL,
    total_revenue     DOUBLE       NULL,
    ebitda            DOUBLE       NULL,
    free_cashflow     DOUBLE       NULL,
    dividend_yield    DOUBLE       NULL,
    beta              DOUBLE       NULL,
    week52_high       DOUBLE       NULL,
    week52_low        DOUBLE       NULL,
    updated_at        DATETIME     NOT NULL,
    KEY idx_sector (sector),
    KEY idx_updated (updated_at)
) ENGINE=InnoDB;
"""


def ensure_schema(engine):
    with engine.begin() as conn:
        conn.execute(text(SCHEMA))


# --- Yahoo session -----------------------------------------------------------

class YahooSession:
    """Session carrying the cookie + crumb quoteSummary now requires."""

    def __init__(self):
        self.s = requests.Session()
        # No session-level Accept: /v1/test/getcrumb serves plain text and
        # answers 406 to an "Accept: application/json" request.
        self.s.headers.update({"User-Agent": UA})
        self.crumb = None

    def authenticate(self):
        try:
            self.s.get("https://fc.yahoo.com", timeout=12)
        except requests.RequestException:
            pass  # this call is expected to fail; it is only here for the cookie
        try:
            r = self.s.get("https://query1.finance.yahoo.com/v1/test/getcrumb", timeout=12)
            if r.status_code == 200 and r.text.strip():
                self.crumb = r.text.strip()
                return True
        except requests.RequestException:
            pass
        return False

    def quote_summary(self, ticker):
        if not self.crumb and not self.authenticate():
            return None
        params = {"modules": MODULES, "crumb": self.crumb}
        try:
            r = self.s.get(
                f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{ticker}",
                params=params, timeout=15)
            if r.status_code == 401:            # crumb expired mid-run
                if self.authenticate():
                    params["crumb"] = self.crumb
                    r = self.s.get(
                        f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{ticker}",
                        params=params, timeout=15)
            if r.status_code != 200:
                return None
            res = r.json().get("quoteSummary", {}).get("result")
            return res[0] if res else None
        except (requests.RequestException, ValueError):
            return None


def _num(block, key):
    """Yahoo returns either {'raw': x, 'fmt': '...'} or a bare value."""
    v = (block or {}).get(key)
    if isinstance(v, dict):
        v = v.get("raw")
    if isinstance(v, (int, float)):
        return float(v)
    return None


def parse(ticker, data):
    profile = data.get("assetProfile", {}) or {}
    price = data.get("price", {}) or {}
    detail = data.get("summaryDetail", {}) or {}
    stats = data.get("defaultKeyStatistics", {}) or {}
    fin = data.get("financialData", {}) or {}

    return {
        "ticker": ticker,
        "company_name": price.get("longName") or price.get("shortName"),
        "sector": profile.get("sector"),
        "industry": profile.get("industry"),
        "market_cap": _num(price, "marketCap") or _num(detail, "marketCap"),
        "enterprise_value": _num(stats, "enterpriseValue"),
        "trailing_pe": _num(detail, "trailingPE"),
        "forward_pe": _num(detail, "forwardPE") or _num(stats, "forwardPE"),
        "price_to_book": _num(stats, "priceToBook"),
        "peg_ratio": _num(stats, "pegRatio"),
        "return_on_equity": _num(fin, "returnOnEquity"),
        "return_on_assets": _num(fin, "returnOnAssets"),
        "profit_margin": _num(fin, "profitMargins") or _num(stats, "profitMargins"),
        "operating_margin": _num(fin, "operatingMargins"),
        "gross_margin": _num(fin, "grossMargins"),
        "revenue_growth": _num(fin, "revenueGrowth"),
        "earnings_growth": _num(fin, "earningsGrowth"),
        "debt_to_equity": _num(fin, "debtToEquity"),
        "current_ratio": _num(fin, "currentRatio"),
        "total_revenue": _num(fin, "totalRevenue"),
        "ebitda": _num(fin, "ebitda"),
        "free_cashflow": _num(fin, "freeCashflow"),
        "dividend_yield": _num(detail, "dividendYield"),
        "beta": _num(detail, "beta") or _num(stats, "beta"),
        "week52_high": _num(detail, "fiftyTwoWeekHigh"),
        "week52_low": _num(detail, "fiftyTwoWeekLow"),
        "updated_at": datetime.now(),
    }


UPSERT = text("""
INSERT INTO fundamentals (
    ticker, company_name, sector, industry, market_cap, enterprise_value,
    trailing_pe, forward_pe, price_to_book, peg_ratio, return_on_equity,
    return_on_assets, profit_margin, operating_margin, gross_margin,
    revenue_growth, earnings_growth, debt_to_equity, current_ratio,
    total_revenue, ebitda, free_cashflow, dividend_yield, beta,
    week52_high, week52_low, updated_at
) VALUES (
    :ticker, :company_name, :sector, :industry, :market_cap, :enterprise_value,
    :trailing_pe, :forward_pe, :price_to_book, :peg_ratio, :return_on_equity,
    :return_on_assets, :profit_margin, :operating_margin, :gross_margin,
    :revenue_growth, :earnings_growth, :debt_to_equity, :current_ratio,
    :total_revenue, :ebitda, :free_cashflow, :dividend_yield, :beta,
    :week52_high, :week52_low, :updated_at
) ON DUPLICATE KEY UPDATE
    company_name=VALUES(company_name), sector=VALUES(sector), industry=VALUES(industry),
    market_cap=VALUES(market_cap), enterprise_value=VALUES(enterprise_value),
    trailing_pe=VALUES(trailing_pe), forward_pe=VALUES(forward_pe),
    price_to_book=VALUES(price_to_book), peg_ratio=VALUES(peg_ratio),
    return_on_equity=VALUES(return_on_equity), return_on_assets=VALUES(return_on_assets),
    profit_margin=VALUES(profit_margin), operating_margin=VALUES(operating_margin),
    gross_margin=VALUES(gross_margin), revenue_growth=VALUES(revenue_growth),
    earnings_growth=VALUES(earnings_growth), debt_to_equity=VALUES(debt_to_equity),
    current_ratio=VALUES(current_ratio), total_revenue=VALUES(total_revenue),
    ebitda=VALUES(ebitda), free_cashflow=VALUES(free_cashflow),
    dividend_yield=VALUES(dividend_yield), beta=VALUES(beta),
    week52_high=VALUES(week52_high), week52_low=VALUES(week52_low),
    updated_at=VALUES(updated_at);
""")


def store(engine, rows):
    if not rows:
        return 0
    with engine.begin() as conn:
        conn.execute(UPSERT, rows)
    return len(rows)


def targets(engine, ticker=None, stale_days=None):
    if ticker:
        return [ticker.upper()]
    sql = "SELECT r.ticker FROM ticker_registry r"
    if stale_days is not None:
        sql += (" LEFT JOIN fundamentals f ON f.ticker = r.ticker"
                " WHERE r.is_active = 1 AND (f.ticker IS NULL"
                " OR f.updated_at < :cutoff)")
        params = {"cutoff": datetime.now() - timedelta(days=stale_days)}
    else:
        sql += " WHERE r.is_active = 1"
        params = {}
    sql += " ORDER BY r.ticker"
    with engine.connect() as conn:
        return [r[0] for r in conn.execute(text(sql), params).fetchall()]


def run(engine, ticker=None, stale_days=None):
    ensure_schema(engine)
    tickers = targets(engine, ticker, stale_days)
    if not tickers:
        print("[fundamentals] Nothing to refresh.")
        return 0

    y = YahooSession()
    if not y.authenticate():
        print("[fundamentals] Could not obtain a Yahoo crumb — aborting.")
        return 1

    print(f"[fundamentals] Refreshing {len(tickers)} tickers...")
    batch, ok, miss = [], 0, []

    for i, t in enumerate(tickers, 1):
        data = y.quote_summary(t)
        if data:
            batch.append(parse(t, data))
            ok += 1
        else:
            miss.append(t)

        if len(batch) >= 50:
            store(engine, batch); batch = []
        if i % 50 == 0 or i == len(tickers):
            print(f"   {i}/{len(tickers)}  ok={ok}  missing={len(miss)}", flush=True)
        time.sleep(REQUEST_DELAY)

    store(engine, batch)
    print(f"[fundamentals] Stored {ok}; {len(miss)} unavailable.")
    if miss[:8]:
        print("   e.g. " + ", ".join(miss[:8]))

    # Individual tickers go missing all the time — delistings, demergers,
    # renamed symbols. That is attrition, not failure, and must not block the
    # nightly pipeline forever. Only a wholesale miss across a real batch means
    # the crumb flow itself broke.
    if ok == 0 and len(tickers) >= 10:
        print("[fundamentals] Every ticker in a large batch failed — "
              "the Yahoo crumb flow is likely broken.")
        return 1
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ingest fundamentals from Yahoo")
    ap.add_argument("--all", action="store_true", help="every active ticker")
    ap.add_argument("--ticker", type=str)
    ap.add_argument("--stale", type=int, metavar="DAYS",
                    help="only refresh rows older than DAYS (or missing)")
    args = ap.parse_args()

    eng = get_engine()
    if args.ticker:
        sys.exit(run(eng, ticker=args.ticker))
    elif args.all or args.stale is not None:
        sys.exit(run(eng, stale_days=args.stale))
    else:
        ap.print_help()
