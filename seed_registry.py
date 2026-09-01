import pandas as pd
import requests
import io
from sqlalchemy import create_engine, text

def get_engine():
    return create_engine("mysql+pymysql://root:admin@localhost:3306/market_data")

def seed_nifty_500():
    engine = get_engine()
    print("🌐 Downloading Official NIFTY 500 Index from NSE Archives...")
    
    url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    
    try:
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code != 200:
            print("❌ Failed to connect to NSE.")
            return
            
        df = pd.read_csv(io.StringIO(response.text))
        
        # Prepare records for the database
        records = []
        for _, row in df.iterrows():
            ticker = f"{row['Symbol'].strip()}.NS"
            company = row['Company Name'].strip()
            industry = row['Industry'].strip()
            # Map basic sector grouping
            sector = industry.split(" - ")[0] if "-" in industry else industry
            
            records.append({
                "ticker": ticker,
                "company_name": company,
                "sector": sector,
                "industry": industry
            })
            
        insert_query = text("""
            INSERT INTO ticker_registry (ticker, company_name, sector, industry, is_active)
            VALUES (:ticker, :company_name, :sector, :industry, 1)
            ON DUPLICATE KEY UPDATE 
                company_name=VALUES(company_name), sector=VALUES(sector), industry=VALUES(industry);
        """)
        
        with engine.begin() as conn:
            conn.execute(insert_query, records)
            
        print(f"✅ Success! {len(records)} stocks added to the registry.")
        print("💡 You can now run `py -3.13 ingest.py` to download 5 years of data for all 500 stocks!")
        print("⚠️ Warning: Ingesting 500 stocks will take about 20 to 30 minutes. Let it run in the background.")
        
    except Exception as e:
        print(f"❌ Error seeding database: {e}")

if __name__ == "__main__":
    seed_nifty_500()