"""
Crypto HMM Market Regime Trainer
================================
Trains a 3-state Gaussian HMM specifically on Bitcoin (BTC/USD) 
using Alpaca Crypto Data to detect Crypto Winters vs. Bull Markets.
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
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame
import config
from core.paths import HMM_MODEL_CRYPTO

logging.basicConfig(level=logging.INFO, format='%(message)s')

def fetch_crypto_data(ticker="BTC/USD", years=8):
    logging.info(f"Downloading {years} years of {ticker} data via Alpaca...")
    
    api_key = getattr(config, 'ALPACA_API_KEY', None)
    secret_key = getattr(config, 'ALPACA_SECRET_KEY', None)
    
    client = CryptoHistoricalDataClient(api_key, secret_key)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years * 365)
    
    req = CryptoBarsRequest(
        symbol_or_symbols=[ticker],
        timeframe=TimeFrame.Day,
        start=start_date,
        end=end_date
    )
    
    bars = client.get_crypto_bars(req)
    data = bars.df.reset_index()
    data = data.rename(columns={'timestamp': 'Date', 'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'})
    data.set_index('Date', inplace=True)
    
    data['Log_Return'] = np.log(data['Close'] / data['Close'].shift(1))
    data['Range'] = (data['High'] - data['Low']) / data['Close']
    
    data.dropna(inplace=True)
    return data

def train_crypto_hmm(data):
    logging.info("Training 3-State Crypto HMM (Handling Heavy Tails)...")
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
    
    logging.info(f"State {calm_state} is BULL MARKET (Low Vol).")
    logging.info(f"State {chop_state} is CHOPPY MARKET (Medium Vol).")
    logging.info(f"State {crash_state} is CRYPTO CRASH / FAT TAIL (Extreme Vol).")
    
    return model, calm_state

def save_crypto_model(model, calm_state):
    packaged_brain = {'model': model, 'calm_state': calm_state}
    with open(HMM_MODEL_CRYPTO, 'wb') as f:
        pickle.dump(packaged_brain, f)
    logging.info(f"✅ 3-State Crypto HMM saved to {HMM_MODEL_CRYPTO}")

if __name__ == "__main__":
    df = fetch_crypto_data("BTC/USD", years=8)
    model, calm_id = train_crypto_hmm(df)
    save_crypto_model(model, calm_id)