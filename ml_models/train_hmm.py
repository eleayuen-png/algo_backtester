"""
Hidden Markov Model (HMM) Market Regime Trainer
===============================================
Downloads historical SPY data via Alpaca, trains a 2-state Gaussian HMM, 
and identifies which state is the "High Volatility" regime.
Saves the trained model to disk for the Live Trader to use.
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
import pickle
import matplotlib.pyplot as plt
import logging
import os
import sys
from datetime import datetime, timedelta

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
from core.paths import HMM_MODEL_EQUITIES, REGIME_PLOT

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def fetch_training_data(ticker="SPY", years=8):
    """Downloads historical data via Alpaca API."""
    logger.info(f"Downloading {years} years of {ticker} data via Alpaca...")
    
    api_key = getattr(config, 'ALPACA_API_KEY', None)
    secret_key = getattr(config, 'ALPACA_SECRET_KEY', None)
    
    if not api_key or api_key == 'YOUR_KEY':
        logger.error("Alpaca API keys missing in config.py")
        sys.exit(1)
        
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
    
    # Feature 1: Log Returns
    data['Log_Return'] = np.log(data['Close'] / data['Close'].shift(1))
    
    # Feature 2: Daily Range (Proxy for intraday volatility)
    data['Range'] = (data['High'] - data['Low']) / data['Close']
    
    data.dropna(inplace=True)
    return data

def train_hmm(data):
    """Trains the HMM on the engineered features."""
    logger.info("Training 3-State Gaussian Hidden Markov Model (Handling Fat Tails)...")
    
    X = data[['Log_Return', 'Range']].values
    
    model = GaussianHMM(n_components=3, covariance_type="full", n_iter=1000, random_state=42)
    model.fit(X)
    
    hidden_states = model.predict(X)
    data['Regime'] = hidden_states
    
    variances = []
    for i in range(3):
        var = np.var(data[data['Regime'] == i]['Log_Return'])
        variances.append((i, var))
        
    variances.sort(key=lambda x: x[1])
    
    calm_state = variances[0][0]
    chop_state = variances[1][0]
    crash_state = variances[2][0]
    
    logger.info(f"State {calm_state} is BULL MARKET (Low Vol).")
    logger.info(f"State {chop_state} is CHOPPY MARKET (Medium Vol).")
    logger.info(f"State {crash_state} is MARKET CRASH / FAT TAIL (Extreme Vol).")
    
    return model, calm_state, data

def visualize_regimes(data, calm_state):
    """Saves a chart showing how the HMM classified historical market crashes."""
    logger.info("Generating regime visualization chart...")
    
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.plot(data.index, data['Close'], color='black', label='SPY Price', linewidth=1)
    
    for i in range(len(data) - 1):
        if data['Regime'].iloc[i] != calm_state:
            ax.axvspan(data.index[i], data.index[i+1], color='red', alpha=0.3, lw=0)
            
    plt.title("HMM Market Regime Detection (Red = High Volatility / Danger)")
    plt.ylabel("SPY Price")
    plt.legend(["SPY Price", "High Volatility Regime"])
    
    plt.savefig(REGIME_PLOT, dpi=300)
    plt.close()

def save_model(model, calm_state):
    """Packages the model and the state mapping into a pickle file."""
    packaged_brain = {
        'model': model,
        'calm_state': calm_state
    }
    
    with open(HMM_MODEL_EQUITIES, 'wb') as f:
        pickle.dump(packaged_brain, f)
        
    logger.info(f"✅ 3-State Equities HMM saved to {HMM_MODEL_EQUITIES}")

if __name__ == "__main__":
    df = fetch_training_data("SPY", years=8)
    trained_model, calm_id, classified_df = train_hmm(df)
    visualize_regimes(classified_df, calm_id)
    save_model(trained_model, calm_id)