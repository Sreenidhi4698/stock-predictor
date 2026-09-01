import pandas as pd
import requests
from sqlalchemy import create_engine, text

def get_engine():
    return create_engine("mysql+pymysql://root:admin@localhost:3306/market_data")

def ingest_macro_data():
    engine = get_engine()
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
            
            df = pd.DataFrame({
                'date': pd.to_datetime(data['timestamp'], unit='s').strftime('%Y-%m-%d'),
                col_name: data['indicators']['quote'][0]['close']
            })
            df.dropna(inplace=True)
            
            if macro_df.empty:
                macro_df = df
            else:
                macro_df = pd.merge(macro_df, df, on='date', how='outer')
        except Exception as e:
            print(f"⚠️ Failed to fetch macro {sym}: {e}")

    if not macro_df.empty:
        macro_df.sort_values('date', inplace=True)
        macro_df.ffill(inplace=True) 
        
        macro_df = macro_df.replace({float('nan'): None})
        
        upsert_query = text("""
            INSERT INTO macro_data (date, nifty_close, usd_inr)
            VALUES (:date, :nifty_close, :usd_inr)
            ON DUPLICATE KEY UPDATE
                nifty_close=VALUES(nifty_close), usd_inr=VALUES(usd_inr);
        """)
        
        records = macro_df.to_dict(orient='records')
        with engine.begin() as conn:
            conn.execute(upsert_query, records)
        print(f"✅ Success! {len(records)} days of Macro data synced to MariaDB.")

if __name__ == "__main__":
    ingest_macro_data()