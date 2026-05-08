"""
Hierarchical Risk Parity (HRP) Allocator
========================================
Downloads recent data for your universe directly from Alpaca, 
cleans the dataset, clusters them by correlation, and assigns optimal risk weights.
"""
import pandas as pd
import numpy as np
import riskfolio as rp
import logging
import os
import warnings
from datetime import datetime, timedelta

import os
import sys

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
import config

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format='%(message)s')

def generate_hrp_weights(ticker_file="tickers.txt"):
    logging.info(f"Reading tickers from {ticker_file}...")
    if not os.path.exists(ticker_file):
        logging.error("Ticker file not found!")
        return

    with open(ticker_file, 'r') as f:
        tickers = [line.split('#')[0].strip().upper() for line in f if line.strip() and not line.startswith('#')]

    # 1. Initialize Alpaca Client
    api_key = getattr(config, 'ALPACA_API_KEY', None)
    secret_key = getattr(config, 'ALPACA_SECRET_KEY', None)
    
    if not api_key or api_key == 'YOUR_ALPACA_API_KEY_HERE':
        logging.error("Alpaca API keys not found in config.py")
        return

    client = StockHistoricalDataClient(api_key, secret_key)
    start_dt = datetime.now() - timedelta(days=2*365) # 2 Years

    logging.info(f"Downloading 2 years of data for {len(tickers)} assets from Alpaca...")
    
    # 2. Chunking to respect Alpaca API URL limits (100 tickers at a time)
    chunk_size = 100
    all_bars = []
    
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i+chunk_size]
        req = StockBarsRequest(
            symbol_or_symbols=chunk,
            timeframe=TimeFrame.Day,
            start=start_dt,
            feed=DataFeed.IEX  # Use IEX feed for free-tier reliability
        )
        try:
            bars = client.get_stock_bars(req)
            if bars.df is not None and not bars.df.empty:
                all_bars.append(bars.df)
        except Exception as e:
            logging.warning(f"Failed to fetch a chunk of data: {e}")

    if not all_bars:
        logging.error("No data fetched from Alpaca. Exiting.")
        return

    # Combine all chunks and pivot into a matrix of closing prices
    data_df = pd.concat(all_bars).reset_index()
    close_prices = data_df.pivot(index='timestamp', columns='symbol', values='close')

    # --- BULLETPROOF QUANT DATA CLEANING PIPELINE ---
    logging.info("Cleaning data and removing incomplete assets...")
    
    # A. Drop assets missing more than 5% of trading days (Removes recent IPOs)
    threshold = int(len(close_prices) * 0.95)
    close_prices = close_prices.dropna(axis=1, thresh=threshold)
    
    # B. Forward-fill and backward-fill any remaining tiny gaps (e.g., trading halts)
    close_prices = close_prices.ffill().bfill()
    
    # C. Calculate daily percentage returns
    returns = close_prices.pct_change()
    
    # D. Remove mathematical Infinities
    returns = returns.replace([np.inf, -np.inf], np.nan)
    
    # E. Drop the first row (always NaN due to pct_change) and any unfixable rows
    returns = returns.dropna(axis=0, how='any')
    
    # F. CRITICAL FIX: Drop assets with 0 variance (Flatlined stocks crash the covariance matrix)
    variances = returns.var()
    returns = returns.loc[:, variances > 0.0]

    logging.info(f"Data cleaned. {returns.shape[1]} valid assets remaining for allocation.")
    logging.info("\nCalculating Hierarchical Risk Parity (HRP) clusters...")
    
    try:
        # SENIOR QUANT FIX: Use HCPortfolio (Hierarchical Clustering Portfolio)
        # The standard Portfolio class is for Markowitz, HCPortfolio is specifically for HRP!
        port = rp.HCPortfolio(returns=returns)
        
        # Optimize using HRP
        # HCPortfolio calculates the distance matrices internally, so we don't need assets_stats.
        # We also restore the mathematically correct HRP parameters.
        weights = port.optimization(
            model='HERC',            # <-- SENIOR QUANT UPGRADE: HERC (Hierarchical Equal Risk Contribution)
            codependence='pearson', 
            rm='CDaR',               # <-- SENIOR QUANT UPGRADE: CDaR (Conditional Drawdown at Risk)
            rf=0.02,
            linkage='single',
            leaf_order=True
        )

        # --- SENIOR QUANT FIX: ALPHA-TILTED HRP (Solving the Low-Return Bias) ---
        logging.info("Applying Alpha-Tilt to overcome HRP's low-return bias...")
        
        # 1. Calculate the Annualized Expected Return for every asset
        expected_returns = returns.mean() * 252
        
        # 2. Create a "Tilt Multiplier"
        # We clip the lower bound to 0.01. This ensures assets with negative or 
        # zero returns are heavily penalized (shrunk to 1% of their HRP weight), 
        # but not entirely deleted, preserving some mathematical diversification.
        tilt_multipliers = expected_returns.clip(lower=0.01)
        
        # 3. Multiply the base HRP weights by the Return Multiplier
        weights['weights'] = weights['weights'].multiply(tilt_multipliers)
        
        # 4. Re-normalize the weights so they perfectly equal 1.0 (100% of capital)
        weights['weights'] = weights['weights'] / weights['weights'].sum()
        # ------------------------------------------------------------------------

        # Save the optimal allocations
        weights.to_csv("hrp_weights.csv")
        logging.info("SUCCESS! Optimal Alpha-Tilted weights saved to hrp_weights.csv")
        
        # Print top 15 allocations
        print("\n--- TOP 15 OPTIMAL PORTFOLIO ALLOCATIONS (ALPHA-TILTED) ---")
        print((weights.sort_values(by='weights', ascending=False) * 100).head(15))
        
    except Exception as e:
        logging.error(f"HRP Optimization mathematically failed: {e}")

if __name__ == "__main__":
    generate_hrp_weights()