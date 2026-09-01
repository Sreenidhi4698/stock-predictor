import pandas as pd
import pandas_ta as ta
import numpy as np
import argparse
from sqlalchemy import create_engine, text

def get_engine():
    return create_engine("mysql+pymysql://root:admin@localhost:3306/market_data")

def get_active_tickers(engine):
    query = "SELECT ticker FROM ticker_registry WHERE is_active = 1"
    with engine.connect() as conn:
        return [row[0] for row in conn.execute(text(query)).fetchall()]

def engineer_features(ticker, engine):
    print(f"📊 Engineering metrics for {ticker}...")
    
    df = pd.read_sql(f"SELECT date, ticker, open, high, low, close, volume FROM daily_stock_data WHERE ticker='{ticker}' ORDER BY date ASC", engine)
    if df.empty: return

    # 1. Join Macro Data (NIFTY and USD/INR)
    macro_df = pd.read_sql("SELECT * FROM macro_data ORDER BY date ASC", engine)
    macro_df['date'] = pd.to_datetime(macro_df['date']).dt.strftime('%Y-%m-%d')
    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    
    df = pd.merge(df, macro_df, on='date', how='left')
    df['nifty_close'] = df['nifty_close'].ffill().bfill()
    df['usd_inr'] = df['usd_inr'].ffill().bfill()

    # 2. Join News Sentiment
    sentiment_query = f"SELECT DATE(date) as date, AVG(article_sentiment) as daily_sentiment FROM stock_news WHERE ticker='{ticker}' GROUP BY DATE(date)"
    sentiment_df = pd.read_sql(sentiment_query, engine)
    
    if not sentiment_df.empty:
        sentiment_df['date'] = pd.to_datetime(sentiment_df['date']).dt.strftime('%Y-%m-%d')
        df = pd.merge(df, sentiment_df, on='date', how='left')
        df['daily_sentiment_score'] = df['daily_sentiment'].fillna(0.0)
        df.drop(columns=['daily_sentiment'], inplace=True)
    else:
        df['daily_sentiment_score'] = 0.0

    # 3. Technical Indicators (Safely handles new IPOs with missing history)
    df['sma_50'] = ta.sma(df['close'], length=50) if len(df) >= 50 else df['close']
    df['sma_200'] = ta.sma(df['close'], length=200) if len(df) >= 200 else df['close']
    df['rsi_14'] = ta.rsi(df['close'], length=14) if len(df) >= 14 else 50.0
    
    macd = ta.macd(df['close']) if len(df) >= 26 else None
    if macd is not None and not macd.empty and len(macd.columns) >= 3:
        df['macd'], df['macd_signal'], df['macd_hist'] = macd.iloc[:, 0], macd.iloc[:, 1], macd.iloc[:, 2]
    else:
        df['macd'], df['macd_signal'], df['macd_hist'] = 0.0, 0.0, 0.0
    
    bbands = ta.bbands(df['close'], length=20) if len(df) >= 20 else None
    if bbands is not None and not bbands.empty and len(bbands.columns) >= 3:
        df['bb_lower'], df['bb_upper'] = bbands.iloc[:, 0], bbands.iloc[:, 2]
    else:
        df['bb_lower'], df['bb_upper'] = df['close'] * 0.95, df['close'] * 1.05

    # --- FIX: Calculate the missing AI Metrics ---
    atr = ta.atr(df['high'], df['low'], df['close'], length=14) if len(df) >= 14 else None
    df['atr'] = atr if atr is not None else 0.0
    
    obv = ta.obv(df['close'], df['volume'])
    df['obv'] = obv if obv is not None else 0.0
    
    stock_ret = df['close'].pct_change()
    nifty_ret = df['nifty_close'].pct_change()
    df['relative_strength'] = (stock_ret - nifty_ret).fillna(0.0)

    # 4. Machine Learning Targets
    df['target_return_7d'] = (df['close'].shift(-7) / df['close']) - 1
    df['target_return_30d'] = (df['close'].shift(-30) / df['close']) - 1
    
    # 5. Clean up for MariaDB
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.astype(object).where(pd.notnull(df), None)

    upsert_query = text("""
        INSERT INTO daily_stock_data (
            date, ticker, open, high, low, close, volume,
            sma_50, sma_200, rsi_14, macd, macd_signal, macd_hist, bb_upper, bb_lower,
            daily_sentiment_score, nifty_close, usd_inr, target_return_7d, target_return_30d,
            atr, obv, relative_strength
        ) VALUES (
            :date, :ticker, :open, :high, :low, :close, :volume,
            :sma_50, :sma_200, :rsi_14, :macd, :macd_signal, :macd_hist, :bb_upper, :bb_lower,
            :daily_sentiment_score, :nifty_close, :usd_inr, :target_return_7d, :target_return_30d,
            :atr, :obv, :relative_strength
        )
        ON DUPLICATE KEY UPDATE
            sma_50=VALUES(sma_50), sma_200=VALUES(sma_200), rsi_14=VALUES(rsi_14),
            macd=VALUES(macd), macd_signal=VALUES(macd_signal), macd_hist=VALUES(macd_hist),
            bb_upper=VALUES(bb_upper), bb_lower=VALUES(bb_lower),
            daily_sentiment_score=VALUES(daily_sentiment_score),
            nifty_close=VALUES(nifty_close), usd_inr=VALUES(usd_inr),
            target_return_7d=VALUES(target_return_7d), target_return_30d=VALUES(target_return_30d),
            atr=VALUES(atr), obv=VALUES(obv), relative_strength=VALUES(relative_strength);
    """)
    
    with engine.begin() as conn:
        conn.execute(upsert_query, df.to_dict(orient='records'))
    print(f"   -> Features updated.")

if __name__ == "__main__":
    engine = get_engine()
    parser = argparse.ArgumentParser()
    parser.add_argument('--ticker', type=str)
    args = parser.parse_args()
    
    if args.ticker:
        engineer_features(args.ticker.upper().strip(), engine)
    else:
        for ticker in get_active_tickers(engine):
            engineer_features(ticker, engine)