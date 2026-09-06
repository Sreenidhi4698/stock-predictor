import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
import os
import requests
import argparse
import shap
import json
import prediction_log as plog

def get_engine():
    return create_engine("mysql+pymysql://root:admin@localhost:3306/market_data")

# Canonical feature contract. Anything that scores or serves this model must
# build its inputs through _normalize_features() so the columns cannot drift.
FEATURES = [
    'sma_50_dist', 'sma_200_dist', 'rsi_14', 'macd_norm',
    'bb_position', 'atr_norm', 'obv_trend', 'relative_strength',
    'daily_sentiment_score', 'nifty_trend', 'usd_trend'
]

def _normalize_features(df):
    """Derive the model's input columns from raw daily_stock_data rows.

    NOTE: nifty_trend / usd_trend / obv_trend use positional pct_change(7) on a
    frame that interleaves every ticker, so they are computed across ticker
    boundaries and carry no real signal today. Left as-is deliberately: fixing
    it changes the model, and we want the scorecard to establish a baseline for
    the CURRENT model first.
    """
    df = df.copy()
    df['sma_50_dist'] = (df['close'] - df['sma_50']) / df['sma_50']
    df['sma_200_dist'] = (df['close'] - df['sma_200']) / df['sma_200']
    df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
    df['macd_norm'] = df['macd_hist'] / df['close']
    df['atr_norm'] = df['atr'] / df['close']
    df['nifty_trend'] = df['nifty_close'].pct_change(7)
    df['usd_trend'] = df['usd_inr'].pct_change(7)
    df['obv_trend'] = df['obv'].pct_change(7)

    for col in FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def get_ollama_justification(ticker, row_data, pred_7, pred_30):
    """Beginner-friendly rationale from a local model.

    NO LONGER CALLED FROM THE NIGHTLY RUN. It used to run once per ticker inside
    the prediction loop: ~5s x 500 names = 44 of the 126 minute pipeline, for
    text that nothing displays. The stock page shows the thesis narrative from
    thesis.py instead, which is generated on demand and cached, so this was
    producing 500 paragraphs a night for nobody.

    Kept because it still works and is a reasonable per-ticker explainer; wire
    it back in behind an explicit flag if the challenger model is ever revived.
    """
    prompt = f"""You are a friendly, expert financial advisor. Explain stock market data to a beginner investor in simple, plain English.
    
    Current data for {ticker}:
    - Price: {float(row_data['close']):.2f}
    - RSI (Momentum): {float(row_data['rsi_14']):.2f} (Under 30=oversold, Over 70=overbought)
    - Trend (SMA-50): {float(row_data['sma_50']):.2f} (Price > SMA is positive)
    - News Sentiment: {float(row_data['daily_sentiment_score']):.2f} (Positive=good news, Negative=bad news)
    - Volatility (ATR): {float(row_data['atr']):.2f} (High=panicky market, Low=calm)
    - Rel. Strength vs NIFTY: {float(row_data['relative_strength'])*100:.2f}% (Positive means it's beating the broader market)
    
    My XGBoost AI model predicts the stock will move {pred_7*100:.2f}% over the next 7 days, and {pred_30*100:.2f}% over the next 30 days.

    Write a short, 3-sentence summary for a beginner. Explain WHY the AI might have predicted this movement. Use the metrics provided above to justify the prediction. DO NOT use confusing jargon."""
    
    try:
        res = requests.post("http://localhost:11434/api/generate", json={
            "model": "qwen2.5-coder",
            "prompt": prompt,
            "stream": False
        }, timeout=30)
        return res.json()['response'].strip()
    except Exception as e:
        return f"Ollama engine unavailable or timed out: {e}"

def time_series_split(data, target_col, features):
    data = data.dropna(subset=[target_col] + features)
    data = data.sort_values(['date', 'ticker'])
    
    if len(data) == 0:
        return None, None, None, None
        
    split_idx = int(len(data) * 0.80)
    train_data = data.iloc[:split_idx]
    test_data = data.iloc[split_idx:]
    
    return train_data[features], test_data[features], train_data[target_col], test_data[target_col]

def train_universal_xgboost():
    """Bulk Training Mode: Re-learns the market and generates predictions for ALL stocks."""
    engine = get_engine()
    print("🧠 Fetching Global Market Matrix from MariaDB...")

    df_all = pd.read_sql("SELECT * FROM daily_stock_data ORDER BY date ASC", engine)
    if df_all.empty:
        print("❌ Matrix is empty. Please run ingest.py and features.py first.")
        return

    print("📐 Normalizing features for Universal Model...")
    df_all = _normalize_features(df_all)
    features = FEATURES

    # Training needs matured targets, so it drops the tail of every ticker.
    # Inference must NOT be filtered that way: target_return_30d is NaN for the
    # last 30 bars, so filtering first left `latest_rows` pointing at a bar ~30
    # sessions old — the app was serving six-week-stale numbers as "live".
    df = df_all.dropna(subset=['target_return_7d', 'target_return_30d'])
    df = df.replace([np.inf, -np.inf], 0).fillna(0)
    df_live = df_all.replace([np.inf, -np.inf], 0).fillna(0)

    if df.dropna(subset=features).empty:
        print("❌ CRITICAL: After filtering for features, 0 rows remain.")
        return

    os.makedirs("saved_models", exist_ok=True)

    print("\n--- Training 7-Day XGBoost Engine ---")
    split_result_7 = time_series_split(df, 'target_return_7d', features)
    if split_result_7[0] is None or len(split_result_7[0]) == 0:
        print("⚠️ Insufficient data for 7-Day training.")
        return
        
    X_train_7, X_test_7, y_train_7, y_test_7 = split_result_7
    
    # 1. Load optimal 7-Day DNA if it exists
    params_7d = {'n_estimators': 500, 'learning_rate': 0.05, 'max_depth': 5, 'subsample': 0.8, 'colsample_bytree': 0.8, 'random_state': 42, 'n_jobs': -1}
    if os.path.exists("saved_models/best_params_7d.json"):
        with open("saved_models/best_params_7d.json", "r") as f:
            params_7d.update(json.load(f))
            
    model_7d = xgb.XGBRegressor(**params_7d, early_stopping_rounds=50)
    model_7d.fit(X_train_7, y_train_7, eval_set=[(X_test_7, y_test_7)], verbose=False)
    model_7d.save_model("saved_models/universal_7d_model.json")
    print("💾 7-Day Model saved to disk using Optimized DNA.")

    print("\n--- Training 30-Day XGBoost Engine ---")
    split_result_30 = time_series_split(df, 'target_return_30d', features)
    X_train_30, X_test_30, y_train_30, y_test_30 = split_result_30
    
    # 2. Load optimal 30-Day DNA if it exists
    params_30d = {'n_estimators': 500, 'learning_rate': 0.05, 'max_depth': 5, 'subsample': 0.8, 'colsample_bytree': 0.8, 'random_state': 42, 'n_jobs': -1}
    if os.path.exists("saved_models/best_params_30d.json"):
        with open("saved_models/best_params_30d.json", "r") as f:
            params_30d.update(json.load(f))
            
    model_30d = xgb.XGBRegressor(**params_30d, early_stopping_rounds=50)
    model_30d.fit(X_train_30, y_train_30, eval_set=[(X_test_30, y_test_30)], verbose=False)
    model_30d.save_model("saved_models/universal_30d_model.json")
    print("💾 30-Day Model saved to disk using Optimized DNA.")

    print("\n📈 Running Historical Backtest (Accountability Tracker)...")
    eval_df_7 = df.dropna(subset=['target_return_7d'] + features).copy()
    eval_df_7['pred_7d'] = model_7d.predict(eval_df_7[features].astype(float))
    
    eval_df_30 = df.dropna(subset=['target_return_30d'] + features).copy()
    eval_df_30['pred_30d'] = model_30d.predict(eval_df_30[features].astype(float))
    
    performance_records = []
    for t in df['ticker'].unique():
        t_df_7 = eval_df_7[eval_df_7['ticker'] == t]
        t_df_30 = eval_df_30[eval_df_30['ticker'] == t]
        
        if len(t_df_7) > 0 and len(t_df_30) > 0:
            mae_7 = mean_absolute_error(t_df_7['target_return_7d'], t_df_7['pred_7d'])
            win_7 = ((t_df_7['target_return_7d'] > 0) == (t_df_7['pred_7d'] > 0)).mean()
            
            mae_30 = mean_absolute_error(t_df_30['target_return_30d'], t_df_30['pred_30d'])
            win_30 = ((t_df_30['target_return_30d'] > 0) == (t_df_30['pred_30d'] > 0)).mean()
            
            performance_records.append({
                "ticker": t, "mae_7d": float(mae_7), "win_rate_7d": float(win_7),
                "mae_30d": float(mae_30), "win_rate_30d": float(win_30)
            })

    if performance_records:
        perf_query = text("""
            INSERT INTO model_performance (ticker, mae_7d, win_rate_7d, mae_30d, win_rate_30d)
            VALUES (:ticker, :mae_7d, :win_rate_7d, :mae_30d, :win_rate_30d)
            ON DUPLICATE KEY UPDATE mae_7d=VALUES(mae_7d), win_rate_7d=VALUES(win_rate_7d), mae_30d=VALUES(mae_30d), win_rate_30d=VALUES(win_rate_30d);
        """)
        with engine.begin() as conn:
            conn.execute(perf_query, performance_records)
        print(f"✅ Saved historical accuracy metrics for {len(performance_records)} stocks.")

    print("\n🔮 Generating algorithmic return predictions & LLM Justifications...")
    latest_rows = df_live.dropna(subset=features).groupby('ticker').tail(1)
    predictions_to_save = []
    audit_records = []

    # Initialize SHAP explainer
    explainer_7d = shap.TreeExplainer(model_7d)

    for _, row in latest_rows.iterrows():
        ticker = row['ticker']
        pred_date = row['date']
        
        X_live = row[features].to_frame().T.astype(float)
        
        pred_7 = float(model_7d.predict(X_live)[0])
        pred_30 = float(model_30d.predict(X_live)[0])
        
        # Calculate SHAP Values for the UI
        shap_vals = explainer_7d.shap_values(X_live)
        shap_dict = {feat: float(val) for feat, val in zip(features, shap_vals[0])}
        shap_json = json.dumps(shap_dict)
        
        print(f" -> {ticker:15} | 7D: {pred_7*100:+.2f}% | 30D: {pred_30*100:+.2f}%")

        # The narrative lives in thesis.py now, generated on demand rather than
        # 500 times a night for text nobody reads.
        justification = None
        
        predictions_to_save.append({
            "ticker": ticker, 
            "prediction_date": pred_date, 
            "pred_7d": pred_7, 
            "pred_30d": pred_30,
            "justification": justification,
            "shap_values": shap_json  # NEW: Saving the X-Ray data
        })

        # Immutable audit trail: one row per call, scored later against reality.
        for horizon, pred in ((7, pred_7), (30, pred_30)):
            audit_records.append({
                "ticker": ticker,
                "made_on": pred_date,
                "horizon_days": horizon,
                "predicted_return": pred,
                "price_at_prediction": row['close'],
            })

    if audit_records:
        plog.ensure_schema(engine)
        n = plog.log_predictions(
            engine, audit_records,
            plog.model_fingerprint("saved_models/universal_7d_model.json",
                                   "saved_models/universal_30d_model.json"),
        )
        print(f"📝 Logged {n} predictions to prediction_log for future scoring.")

    upsert_query = text("""
        INSERT INTO latest_predictions (ticker, prediction_date, predicted_return_7d, predicted_return_30d, justification, shap_values)
        VALUES (:ticker, :prediction_date, :pred_7d, :pred_30d, :justification, :shap_values)
        ON DUPLICATE KEY UPDATE 
            prediction_date=VALUES(prediction_date), 
            predicted_return_7d=VALUES(predicted_return_7d), 
            predicted_return_30d=VALUES(predicted_return_30d),
            justification=VALUES(justification),
            shap_values=VALUES(shap_values);
    """)

    if predictions_to_save:
        with engine.begin() as conn:
            conn.execute(upsert_query, predictions_to_save)
        print("\n✅ Success! All system asset projections and justifications updated.")

def run_fast_inference(ticker):
    """JIT Fast Inference: Loads saved models and infers a single stock instantly for the UI."""
    engine = get_engine()
    print(f"⚡ Running Fast-Inference for {ticker}...")
    
    df = pd.read_sql(f"SELECT * FROM daily_stock_data WHERE ticker='{ticker}' ORDER BY date ASC", engine)
    
    print("📐 Normalizing features for JIT Inference...")
    df = _normalize_features(df)
    df = df.replace([np.inf, -np.inf], 0).fillna(0)
    features = FEATURES

    try:
        model_7d = xgb.XGBRegressor()
        model_7d.load_model("saved_models/universal_7d_model.json")
        model_30d = xgb.XGBRegressor()
        model_30d.load_model("saved_models/universal_30d_model.json")
    except Exception as e:
        print(f"❌ Saved models not found. Run full training without args first. Error: {e}")
        return

    eval_df = df.dropna(subset=['target_return_7d', 'target_return_30d'] + features).copy()
    if not eval_df.empty:
        eval_df['pred_7d'] = model_7d.predict(eval_df[features].astype(float))
        eval_df['pred_30d'] = model_30d.predict(eval_df[features].astype(float))
        
        mae_7 = mean_absolute_error(eval_df['target_return_7d'], eval_df['pred_7d'])
        win_7 = ((eval_df['target_return_7d'] > 0) == (eval_df['pred_7d'] > 0)).mean()
        mae_30 = mean_absolute_error(eval_df['target_return_30d'], eval_df['pred_30d'])
        win_30 = ((eval_df['target_return_30d'] > 0) == (eval_df['pred_30d'] > 0)).mean()
        
        perf_query = text("""
            INSERT INTO model_performance (ticker, mae_7d, win_rate_7d, mae_30d, win_rate_30d)
            VALUES (:ticker, :mae_7d, :win_rate_7d, :mae_30d, :win_rate_30d)
            ON DUPLICATE KEY UPDATE mae_7d=VALUES(mae_7d), win_rate_7d=VALUES(win_rate_7d), mae_30d=VALUES(mae_30d), win_rate_30d=VALUES(win_rate_30d);
        """)
        with engine.begin() as conn:
            conn.execute(perf_query, {"ticker": ticker, "mae_7d": float(mae_7), "win_rate_7d": float(win_7), "mae_30d": float(mae_30), "win_rate_30d": float(win_30)})
        
    latest_rows = df.dropna(subset=features).tail(1)
    if latest_rows.empty:
        print("❌ Not enough feature data to run inference.")
        return

    row = latest_rows.iloc[0]
    X_live = latest_rows[features].astype(float)
    
    pred_7 = float(model_7d.predict(X_live)[0])
    pred_30 = float(model_30d.predict(X_live)[0])
    
    # Initialize SHAP for the fast inference model
    explainer_7d = shap.TreeExplainer(model_7d)
    shap_vals = explainer_7d.shap_values(X_live)
    shap_dict = {feat: float(val) for feat, val in zip(features, shap_vals[0])}
    shap_json = json.dumps(shap_dict)
    
    # Same as the bulk path: the explanation is the thesis, built on demand.
    justification = None

    # JIT calls are served to the user too, so they get audited like any other.
    plog.ensure_schema(engine)
    plog.log_predictions(
        engine,
        [{"ticker": ticker, "made_on": row['date'], "horizon_days": h,
          "predicted_return": p, "price_at_prediction": row['close']}
         for h, p in ((7, pred_7), (30, pred_30))],
        plog.model_fingerprint("saved_models/universal_7d_model.json",
                               "saved_models/universal_30d_model.json"),
    )

    upsert_query = text("""
        INSERT INTO latest_predictions (ticker, prediction_date, predicted_return_7d, predicted_return_30d, justification, shap_values)
        VALUES (:ticker, :prediction_date, :pred_7d, :pred_30d, :justification, :shap_values)
        ON DUPLICATE KEY UPDATE 
            prediction_date=VALUES(prediction_date), 
            predicted_return_7d=VALUES(predicted_return_7d), 
            predicted_return_30d=VALUES(predicted_return_30d), 
            justification=VALUES(justification),
            shap_values=VALUES(shap_values);
    """)

    with engine.begin() as conn:
        conn.execute(upsert_query, {
            "ticker": ticker, "prediction_date": row['date'],
            "pred_7d": pred_7, "pred_30d": pred_30, 
            "justification": justification, "shap_values": shap_json
        })
    print(f"✅ Fast inference & Justification complete for {ticker}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ticker', type=str, help="Target specific ticker for fast inference")
    args = parser.parse_args()
    
    if args.ticker:
        run_fast_inference(args.ticker.upper().strip())
    else:
        train_universal_xgboost()