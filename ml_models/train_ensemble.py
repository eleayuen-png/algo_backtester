"""
Train XGBoost Meta-Model (Triple Barrier Method & CPCV)
=======================================================
Downloads SPY data via Alpaca, generates Technical Signals, 
and trains the XGBoost Meta-Labeling Model.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import logging
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime, timedelta
from sklearn.model_selection import TimeSeriesSplit

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

# ✅ CLEAN ABSOLUTE IMPORTS (No sys.path.append hacks!)
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
import config
from core.paths import RF_META_MODEL, FEATURE_IMPORTANCE_EQUITIES

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def fetch_alpaca_data(ticker="SPY", years=8):
    api_key = getattr(config, 'ALPACA_API_KEY', None)
    secret_key = getattr(config, 'ALPACA_SECRET_KEY', None)
    client = StockHistoricalDataClient(api_key, secret_key)
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years * 365)
    
    req = StockBarsRequest(
        symbol_or_symbols=[ticker],
        timeframe=TimeFrame.Day,
        start=start_date,
        end=end_date,
        feed=DataFeed.IEX
    )
    
    bars = client.get_stock_bars(req)
    data = bars.df.reset_index()
    data = data.rename(columns={'timestamp': 'Date', 'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'})
    data.set_index('Date', inplace=True)
    return data

def get_frac_diff(series, d=0.4, window=20):
    weights = [1.0]
    for k in range(1, window):
        weights.append(-weights[-1] * (d - k + 1) / k)
    weights = np.array(weights[::-1])
    return series.rolling(window=window).apply(lambda x: np.sum(weights * x), raw=True)

def engineer_features_and_tbm(data):
    logging.info("Engineering Features and Generating Primary Signals...")
    
    delta = data['Close'].diff()
    gains = delta.clip(lower=0).ewm(span=14, adjust=False).mean()
    losses = (-delta.clip(upper=0)).ewm(span=14, adjust=False).mean()
    data['RSI'] = 100 - (100 / (1 + (gains / losses)))
    
    bb_mean = data['Close'].rolling(window=20).mean()
    bb_std = data['Close'].rolling(window=20).std()
    data['BB_Z'] = (data['Close'] - bb_mean) / bb_std
    
    fast_ema = data['Close'].ewm(span=12, adjust=False).mean()
    slow_ema = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = fast_ema - slow_ema
    
    data['Frac_Diff'] = get_frac_diff(data['Close'], d=0.4)
    data['Daily_Vol'] = data['Close'].pct_change().rolling(20).std()

    data['Primary_Signal'] = np.where(data['MACD'] > 0, 1, -1)
    
    logging.info("Calculating Triple Barrier Method (TBM) Path-Dependent Labels...")
    horizon = 10
    pt_sl_ratio = 2.0
    labels = pd.Series(0, index=data.index)
    
    closes = data['Close'].values
    vols = data['Daily_Vol'].values
    signals = data['Primary_Signal'].values
    
    for i in range(len(closes) - horizon):
        if np.isnan(vols[i]): continue
        
        entry_price = closes[i]
        volatility = vols[i]
        direction = signals[i]
        
        pt_price = entry_price * (1 + (volatility * pt_sl_ratio * direction))
        sl_price = entry_price * (1 - (volatility * direction))
        
        success = 0 
        
        for j in range(1, horizon + 1):
            future_price = closes[i + j]
            if direction == 1: 
                if future_price >= pt_price:
                    success = 1; break
                elif future_price <= sl_price:
                    success = 0; break
            elif direction == -1: 
                if future_price <= pt_price: 
                    success = 1; break
                elif future_price >= sl_price:
                    success = 0; break
                    
        labels.iloc[i] = success

    data['Meta_Label'] = labels
    return data.dropna()

def purged_walk_forward_split(data_len, n_splits=5, embargo_days=15):
    test_size = data_len // (n_splits + 1)
    for i in range(1, n_splits + 1):
        train_end = i * test_size
        test_start = train_end + embargo_days 
        test_end = test_start + test_size
        if test_end > data_len: test_end = data_len
        if test_start < data_len:
            yield list(range(0, train_end)), list(range(test_start, test_end))

def train_model():
    logging.info("Downloading training data (8 years of SPY via Alpaca)...")
    data = fetch_alpaca_data("SPY", years=8)
    data = engineer_features_and_tbm(data)
    
    features = ['RSI', 'BB_Z', 'MACD', 'Frac_Diff']
    X = data[features]
    y = data['Meta_Label']
    
    win_rate = y.mean()
    logging.info(f"Base Strategy Win Rate (Before Meta-Model): {win_rate:.2%}")
    logging.info("Training XGBoost Meta-Model via Purged Cross-Validation...")
    
    model = xgb.XGBClassifier(
        n_estimators=300, 
        max_depth=3,
        learning_rate=0.05, 
        eval_metric='logloss',
        random_state=42
    )
    
    cv_scores = []
    fold = 1
    for train_index, test_index in purged_walk_forward_split(len(X), n_splits=5, embargo_days=15):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)
        cv_scores.append(score)
        logging.info(f"Purged Fold {fold} OOS Accuracy: {score:.2%}")
        fold += 1
        
    logging.info(f"Average Purged OOS Accuracy: {np.mean(cv_scores):.2%}")
    logging.info("Fitting final XGBoost model on full dataset...")
    model.fit(X, y)
    
    importances = model.feature_importances_
    plt.figure(figsize=(8, 5))
    plt.bar(features, importances, color='teal')
    plt.title('XGBoost Meta-Model Feature Importance')
    
    plt.savefig(FEATURE_IMPORTANCE_EQUITIES)
    plt.close()
    
    with open(RF_META_MODEL, 'wb') as f: 
        pickle.dump(model, f)
    logging.info(f"✅ XGBoost Meta-Model saved to {RF_META_MODEL}")

if __name__ == "__main__":
    train_model()