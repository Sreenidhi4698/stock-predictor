"""
Portfolio: transactions, FIFO cost basis, P&L and tax lots.

Design rule: transactions are IMMUTABLE and are the only stored truth. Positions,
cost basis, realised gains and tax classification are all *derived* by replaying
them. Never store a mutable "current holding" — the moment you do, you lose the
history that makes cost basis and tax computable, and you can never recompute
after finding a bug.

Money is Decimal throughout. FIFO consumes lots by repeated subtraction, and
float error accumulates in exactly that pattern.

Tax (Indian listed equity, post-2024-budget rules):
    holding period <= 12 months -> STCG
    holding period >  12 months -> LTCG
Rates are applied at reporting time, not stored, so a rate change never
invalidates history. Confirm current rates before relying on the numbers.

CLI
---
    py -3.13 portfolio.py --init
    py -3.13 portfolio.py --buy  RELIANCE.NS --qty 10 --price 2840.50 --date 2026-03-11
    py -3.13 portfolio.py --sell RELIANCE.NS --qty 4  --price 3120.00 --date 2026-08-20
    py -3.13 portfolio.py --positions
    py -3.13 portfolio.py --tax --fy 2026
"""

import argparse
import os
from collections import deque
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd
from sqlalchemy import create_engine, text

DB_URL = os.environ.get(
    "MARKET_DB_URL", "mysql+pymysql://root:admin@localhost:3306/market_data"
)

# Indian listed equity: the long-term boundary is 12 months.
LTCG_MONTHS = 12
ZERO = Decimal("0")
PAISE = Decimal("0.01")


def get_engine():
    return create_engine(DB_URL)


SCHEMA = """
CREATE TABLE IF NOT EXISTS portfolio_transactions (
    id          BIGINT AUTO_INCREMENT PRIMARY KEY,
    ticker      VARCHAR(32)     NOT NULL,
    txn_date    DATE            NOT NULL,
    txn_type    VARCHAR(4)      NOT NULL,
    quantity    DECIMAL(18,4)   NOT NULL,
    price       DECIMAL(18,4)   NOT NULL,
    fees        DECIMAL(18,4)   NOT NULL DEFAULT 0,
    notes       VARCHAR(500)    NULL,
    created_at  DATETIME        NOT NULL,
    KEY idx_ticker_date (ticker, txn_date, id),
    KEY idx_date (txn_date)
) ENGINE=InnoDB;
"""


def ensure_schema(engine):
    with engine.begin() as conn:
        conn.execute(text(SCHEMA))


def _d(v):
    """Coerce to Decimal without going through binary float."""
    if isinstance(v, Decimal):
        return v
    return Decimal(str(v))


def _money(v):
    return _d(v).quantize(PAISE, rounding=ROUND_HALF_UP)


def _is_long_term(buy_date, sell_date):
    """True if held strictly longer than 12 months.

    Uses calendar months rather than 365 days: a 3 Mar 2025 buy sold on
    3 Mar 2026 is exactly 12 months and therefore still short-term; 4 Mar 2026
    is long-term. Day-count approximations get this boundary wrong.
    """
    anniversary_year = buy_date.year + (buy_date.month + LTCG_MONTHS - 1) // 12
    anniversary_month = (buy_date.month + LTCG_MONTHS - 1) % 12 + 1
    day = min(buy_date.day, _days_in_month(anniversary_year, anniversary_month))
    anniversary = date(anniversary_year, anniversary_month, day)
    return sell_date > anniversary


def _days_in_month(year, month):
    if month == 12:
        return 31
    return (date(year, month + 1, 1) - date(year, month, 1)).days


# --- FIFO ENGINE (pure function — no DB, fully testable) ----------------------

def compute_lots(transactions):
    """Replay transactions FIFO.

    transactions: iterable of dicts with keys
        ticker, txn_date, txn_type ('BUY'/'SELL'), quantity, price, fees
        Must already be ordered by (txn_date, id).

    Returns (open_lots, realised, errors):
        open_lots : list of dicts — remaining quantity with its original cost
        realised  : list of dicts — one row per lot consumed by a sell
        errors    : list of strings — sells with no matching inventory
    """
    books = {}          # ticker -> deque of open lots
    open_lots = []
    realised = []
    errors = []

    for txn in transactions:
        ticker = txn["ticker"]
        qty = _d(txn["quantity"])
        price = _d(txn["price"])
        fees = _d(txn.get("fees") or 0)
        tdate = txn["txn_date"]
        if isinstance(tdate, datetime):
            tdate = tdate.date()

        book = books.setdefault(ticker, deque())

        if txn["txn_type"].upper() == "BUY":
            # Buy-side fees capitalise into cost basis.
            book.append({
                "ticker": ticker,
                "buy_date": tdate,
                "quantity": qty,
                "price": price,
                "fee_per_unit": (fees / qty) if qty else ZERO,
                "txn_id": txn.get("id"),
            })
            continue

        # SELL — consume oldest lots first.
        remaining = qty
        # Sell-side fees spread across the units sold in this transaction.
        sell_fee_per_unit = (fees / qty) if qty else ZERO

        while remaining > 0:
            if not book:
                errors.append(
                    f"{ticker}: sell of {remaining} on {tdate} exceeds holdings"
                )
                break

            lot = book[0]
            take = min(remaining, lot["quantity"])

            cost = take * (lot["price"] + lot["fee_per_unit"])
            proceeds = take * (price - sell_fee_per_unit)

            realised.append({
                "ticker": ticker,
                "buy_date": lot["buy_date"],
                "sell_date": tdate,
                "quantity": take,
                "buy_price": lot["price"],
                "sell_price": price,
                "cost": cost,
                "proceeds": proceeds,
                "gain": proceeds - cost,
                "term": "LTCG" if _is_long_term(lot["buy_date"], tdate) else "STCG",
                "holding_days": (tdate - lot["buy_date"]).days,
            })

            lot["quantity"] -= take
            remaining -= take
            if lot["quantity"] <= 0:
                book.popleft()

    for ticker, book in books.items():
        for lot in book:
            if lot["quantity"] > 0:
                open_lots.append(lot)

    return open_lots, realised, errors


# --- DB-BACKED VIEWS ---------------------------------------------------------

def load_transactions(engine, ticker=None):
    sql = ("SELECT id, ticker, txn_date, txn_type, quantity, price, fees "
           "FROM portfolio_transactions")
    params = {}
    if ticker:
        sql += " WHERE ticker = :t"
        params["t"] = ticker
    sql += " ORDER BY txn_date ASC, id ASC"
    df = pd.read_sql(text(sql), engine, params=params)
    return df.to_dict(orient="records")


def record_transaction(engine, ticker, txn_date, txn_type, quantity, price,
                       fees=0, notes=None):
    txn_type = txn_type.upper()
    if txn_type not in ("BUY", "SELL"):
        raise ValueError("txn_type must be BUY or SELL")
    if _d(quantity) <= 0 or _d(price) < 0:
        raise ValueError("quantity must be > 0 and price >= 0")

    ticker = ticker.upper()
    txn_date = pd.to_datetime(txn_date).date()

    # A sell that exceeds inventory is almost always a typo. Catch it here
    # rather than letting it silently corrupt every downstream number.
    if txn_type == "SELL":
        existing = load_transactions(engine, ticker)
        held = sum(_d(l["quantity"]) for l in compute_lots(existing)[0])
        if _d(quantity) > held:
            raise ValueError(
                f"Cannot sell {quantity} {ticker} — you hold {held}."
            )

    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO portfolio_transactions
                (ticker, txn_date, txn_type, quantity, price, fees, notes, created_at)
            VALUES (:ticker, :txn_date, :txn_type, :quantity, :price, :fees, :notes, :created_at)
        """), {
            "ticker": ticker, "txn_date": txn_date, "txn_type": txn_type,
            "quantity": _d(quantity), "price": _d(price), "fees": _d(fees),
            "notes": notes, "created_at": datetime.now(),
        })


def latest_prices(engine, tickers):
    if not tickers:
        return {}
    from sqlalchemy import bindparam
    stmt = text("""
        SELECT d.ticker, d.close, d.date
          FROM daily_stock_data d
          JOIN (SELECT ticker, MAX(date) md FROM daily_stock_data
                 WHERE ticker IN :tickers GROUP BY ticker) m
            ON d.ticker = m.ticker AND d.date = m.md
    """).bindparams(bindparam("tickers", expanding=True))
    df = pd.read_sql(stmt, engine, params={"tickers": list(tickers)})
    return {r["ticker"]: (_d(r["close"]), r["date"]) for _, r in df.iterrows()}


def get_positions(engine):
    """Open positions with cost basis, market value and unrealised P&L."""
    txns = load_transactions(engine)
    open_lots, realised, errors = compute_lots(txns)

    by_ticker = {}
    for lot in open_lots:
        t = by_ticker.setdefault(lot["ticker"], {
            "ticker": lot["ticker"], "quantity": ZERO, "cost": ZERO,
            "lots": [], "oldest_buy": lot["buy_date"],
        })
        unit_cost = lot["price"] + lot["fee_per_unit"]
        t["quantity"] += lot["quantity"]
        t["cost"] += lot["quantity"] * unit_cost
        t["oldest_buy"] = min(t["oldest_buy"], lot["buy_date"])
        t["lots"].append(lot)

    prices = latest_prices(engine, list(by_ticker))
    today = date.today()
    out = []

    for t in by_ticker.values():
        px, as_of = prices.get(t["ticker"], (None, None))
        avg_cost = t["cost"] / t["quantity"] if t["quantity"] else ZERO
        market_value = (px * t["quantity"]) if px is not None else None
        unrealised = (market_value - t["cost"]) if market_value is not None else None

        # How much of this position is already long-term, and when the rest turns.
        lt_qty = sum(l["quantity"] for l in t["lots"]
                     if _is_long_term(l["buy_date"], today))
        next_lt = None
        for l in sorted(t["lots"], key=lambda x: x["buy_date"]):
            if not _is_long_term(l["buy_date"], today):
                y = l["buy_date"].year + (l["buy_date"].month + LTCG_MONTHS - 1) // 12
                m = (l["buy_date"].month + LTCG_MONTHS - 1) % 12 + 1
                next_lt = date(y, m, min(l["buy_date"].day, _days_in_month(y, m)))
                break

        out.append({
            "ticker": t["ticker"],
            "quantity": float(t["quantity"]),
            "avg_cost": float(_money(avg_cost)),
            "cost_basis": float(_money(t["cost"])),
            "last_price": float(px) if px is not None else None,
            "price_as_of": str(as_of) if as_of is not None else None,
            "market_value": float(_money(market_value)) if market_value is not None else None,
            "unrealised_pnl": float(_money(unrealised)) if unrealised is not None else None,
            "unrealised_pct": (float(unrealised / t["cost"]) if unrealised is not None
                               and t["cost"] else None),
            "oldest_buy": str(t["oldest_buy"]),
            "long_term_qty": float(lt_qty),
            "short_term_qty": float(t["quantity"] - lt_qty),
            "next_ltcg_date": str(next_lt) if next_lt else None,
        })

    out.sort(key=lambda r: r["market_value"] or 0, reverse=True)
    return {"positions": out, "warnings": errors}


def get_realised(engine, fy=None):
    """Realised gains, optionally for one Indian financial year (Apr-Mar).

    `fy=2026` means 1 Apr 2026 - 31 Mar 2027.
    """
    txns = load_transactions(engine)
    _, realised, _ = compute_lots(txns)

    if fy is not None:
        start, end = date(fy, 4, 1), date(fy + 1, 3, 31)
        realised = [r for r in realised if start <= r["sell_date"] <= end]

    return realised


def tax_summary(engine, fy=None):
    realised = get_realised(engine, fy)
    stcg = sum((r["gain"] for r in realised if r["term"] == "STCG"), ZERO)
    ltcg = sum((r["gain"] for r in realised if r["term"] == "LTCG"), ZERO)
    return {
        "financial_year": f"{fy}-{fy+1}" if fy else "all time",
        "events": len(realised),
        "stcg_gain": float(_money(stcg)),
        "ltcg_gain": float(_money(ltcg)),
        "total_gain": float(_money(stcg + ltcg)),
        "note": ("Indian listed equity: STCG applies at or under 12 months, "
                 "LTCG above, with an annual LTCG exemption. Confirm current "
                 "rates and thresholds before filing."),
    }


def portfolio_summary(engine):
    pos = get_positions(engine)["positions"]
    invested = sum(_d(p["cost_basis"]) for p in pos)
    value = sum(_d(p["market_value"]) for p in pos if p["market_value"] is not None)
    realised = get_realised(engine)
    realised_total = sum((r["gain"] for r in realised), ZERO)
    return {
        "open_positions": len(pos),
        "invested_capital": float(_money(invested)),
        "market_value": float(_money(value)),
        "unrealised_pnl": float(_money(value - invested)),
        "unrealised_pct": float((value - invested) / invested) if invested else None,
        "realised_pnl": float(_money(realised_total)),
        "total_pnl": float(_money(value - invested + realised_total)),
    }


# --- CLI ---------------------------------------------------------------------

def _print_positions(engine):
    data = get_positions(engine)
    rows = data["positions"]
    if not rows:
        print("No open positions.")
        return
    print()
    print(f"{'TICKER':<16}{'QTY':>9}{'AVG':>11}{'LAST':>11}"
          f"{'VALUE':>13}{'P&L':>13}{'P&L%':>9}  LTCG")
    print("-" * 96)
    for p in rows:
        pnl = p["unrealised_pnl"]
        pct = p["unrealised_pct"]
        lt = "all" if p["short_term_qty"] == 0 else (p["next_ltcg_date"] or "-")
        print(f"{p['ticker']:<16}{p['quantity']:>9,.0f}{p['avg_cost']:>11,.2f}"
              f"{(p['last_price'] or 0):>11,.2f}{(p['market_value'] or 0):>13,.2f}"
              f"{(pnl or 0):>+13,.2f}{(pct*100 if pct is not None else 0):>+8.2f}%  {lt}")
    s = portfolio_summary(engine)
    print("-" * 96)
    print(f"{'TOTAL':<16}{'':>9}{'':>11}{'':>11}{s['market_value']:>13,.2f}"
          f"{s['unrealised_pnl']:>+13,.2f}"
          f"{(s['unrealised_pct']*100 if s['unrealised_pct'] is not None else 0):>+8.2f}%")
    if s["realised_pnl"]:
        print(f"{'realised':<16}{'':>44}{s['realised_pnl']:>+13,.2f}")
    for w in data["warnings"]:
        print(f"  ! {w}")
    print()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Portfolio tracking with FIFO cost basis")
    p.add_argument("--init", action="store_true")
    p.add_argument("--buy", type=str, metavar="TICKER")
    p.add_argument("--sell", type=str, metavar="TICKER")
    p.add_argument("--qty", type=str)
    p.add_argument("--price", type=str)
    p.add_argument("--fees", type=str, default="0")
    p.add_argument("--date", type=str, help="YYYY-MM-DD (default: today)")
    p.add_argument("--notes", type=str)
    p.add_argument("--positions", action="store_true")
    p.add_argument("--realised", action="store_true")
    p.add_argument("--tax", action="store_true")
    p.add_argument("--fy", type=int, help="Indian FY start year, e.g. 2026")
    args = p.parse_args()

    eng = get_engine()

    if args.init:
        ensure_schema(eng)
        print("[init] portfolio_transactions ready.")

    if args.buy or args.sell:
        ensure_schema(eng)
        ticker = args.buy or args.sell
        kind = "BUY" if args.buy else "SELL"
        if not args.qty or not args.price:
            p.error("--qty and --price are required with --buy/--sell")
        record_transaction(eng, ticker, args.date or date.today(), kind,
                           args.qty, args.price, args.fees, args.notes)
        print(f"[{kind.lower()}] {args.qty} {ticker.upper()} @ {args.price}")
        _print_positions(eng)

    if args.positions:
        _print_positions(eng)

    if args.realised:
        for r in get_realised(eng, args.fy):
            print(f"  {r['ticker']:<16} {r['buy_date']} -> {r['sell_date']} "
                  f"qty {r['quantity']:>8}  gain {float(r['gain']):>+12,.2f}  "
                  f"{r['term']} ({r['holding_days']}d)")

    if args.tax:
        for k, v in tax_summary(eng, args.fy).items():
            print(f"  {k:<18} {v}")

    if not any([args.init, args.buy, args.sell, args.positions, args.realised, args.tax]):
        p.print_help()
