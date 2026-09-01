import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
import optuna
import json
import os

def get_engine():
    return create_engine("mysql+pymysql://root:admin@localhost:3306/market_data")

def time_series_split(data, target_col, features):
    data = data.dropna(subset=[target_col] + features)
    data = data.sort_values(['date', 'ticker'])
    
    if len(data) == 0:
        return None, None, None, None
        
    split_idx = int(len(data) * 0.80)
    train_data = data.iloc[:split_idx]
    test_data = data.iloc[split_idx:]
    
    return train_data[features], test_data[features], train_data[target_col], test_data[target_col]

def prepare_data():
    engine = get_engine()
    print("🧠 Fetching Global Market Matrix for Optimization...")
    df = pd.read_sql("SELECT * FROM daily_stock_data ORDER BY date ASC", engine)
    
    if df.empty:
        raise ValueError("Matrix is empty. Run ingest.py and features.py first.")
        
    df = df.dropna(subset=['target_return_7d', 'target_return_30d'])
    
    print("📐 Normalizing features...")
    df['sma_50_dist'] = (df['close'] - df['sma_50']) / df['sma_50']
    df['sma_200_dist'] = (df['close'] - df['sma_200']) / df['sma_200']
    df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
    df['macd_norm'] = df['macd_hist'] / df['close']
    df['atr_norm'] = df['atr'] / df['close']
    df['nifty_trend'] = df['nifty_close'].pct_change(7)
    df['usd_trend'] = df['usd_inr'].pct_change(7)
    df['obv_trend'] = df['obv'].pct_change(7)
    
    df = df.replace([np.inf, -np.inf], 0).fillna(0)
    
    features = [
        'sma_50_dist', 'sma_200_dist', 'rsi_14', 'macd_norm', 
        'bb_position', 'atr_norm', 'obv_trend', 'relative_strength',
        'daily_sentiment_score', 'nifty_trend', 'usd_trend'
    ]
    
    for col in features:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    return df, features

def objective(trial, X_train, y_train, X_test, y_test):
    """The Optuna objective function. It tests one specific set of hyperparameters."""
    
    # 1. Optuna randomly selects parameters within these smart institutional boundaries
    param = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=100),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 9),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'random_state': 42,
        'n_jobs': -1
    }
    
    # 2. Train the model with these specific settings
    model = xgb.XGBRegressor(**param)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    # 3. Test its accuracy
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    
    # Optuna will try to MINIMIZE this error (MAE)
    return mae

def run_optimization():
    df, features = prepare_data()
    os.makedirs("saved_models", exist_ok=True)
    
    # --- 7-DAY MODEL OPTIMIZATION ---
    print("\n⚔️ Initiating 7-Day Model Hyperparameter Tournament...")
    X_train_7, X_test_7, y_train_7, y_test_7 = time_series_split(df, 'target_return_7d', features)
    
    study_7d = optuna.create_study(direction='minimize')
    study_7d.optimize(lambda trial: objective(trial, X_train_7, y_train_7, X_test_7, y_test_7), n_trials=30)
    
    best_params_7d = study_7d.best_params
    print(f"🏆 Best 7-Day Parameters Found! MAE: {study_7d.best_value:.4f}")
    with open("saved_models/best_params_7d.json", "w") as f:
        json.dump(best_params_7d, f)
        
    # --- 30-DAY MODEL OPTIMIZATION ---
    print("\n⚔️ Initiating 30-Day Model Hyperparameter Tournament...")
    X_train_30, X_test_30, y_train_30, y_test_30 = time_series_split(df, 'target_return_30d', features)
    
    study_30d = optuna.create_study(direction='minimize')
    study_30d.optimize(lambda trial: objective(trial, X_train_30, y_train_30, X_test_30, y_test_30), n_trials=30)
    
    best_params_30d = study_30d.best_params
    print(f"🏆 Best 30-Day Parameters Found! MAE: {study_30d.best_value:.4f}")
    with open("saved_models/best_params_30d.json", "w") as f:
        json.dump(best_params_30d, f)
        
    print("\n✅ Optimization Complete. AI has self-healed and saved new DNA to 'saved_models/'.")

if __name__ == "__main__":
    run_optimization()