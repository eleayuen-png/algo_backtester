"""
import sys
from pathlib import Path

# Add root directory to path for module imports
ROOT_DIR = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(ROOT_DIR))

Cross-Sectional Momentum Rebalancing Engine
===========================================
Market-Neutral Strategy: Ranks the S&P 500 universe by 6-month momentum.
Goes LONG the top 10% (Winners) and SHORT the bottom 10% (Losers).
Generates a target portfolio CSV for the live execution engine.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import logging
import os
from datetime import datetime, timedelta
import sys

# === UNIVERSAL PATH RESOLUTION ===
# Dynamically locate the absolute path of the main 'algo_backtester' folder
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ensure custom modules (core, strategies) can be imported without ModuleNotFoundError
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
import config

logging.basicConfig(level=logging.INFO, format='%(message)s')

def calculate_cross_sectional_momentum(ticker_file="all_us_tickers.txt", lookback_days=126):
    """126 trading days = Approx 6 months"""
    logging.info(f"Reading universe from {ticker_file}...")
    
    if not os.path.exists(ticker_file):
        logging.error(f"Cannot find {ticker_file}. Run fetch_universe.py first.")
        return

    with open(ticker_file, 'r') as f:
        tickers = [line.split('#')[0].strip().upper() for line in f if line.strip() and not line.startswith('#')]
    
    # Upgrade: Use Alpaca to fetch recent volume data and sort the universe by liquidity
    api_key = getattr(config, 'ALPACA_API_KEY', None)
    secret_key = getattr(config, 'ALPACA_SECRET_KEY', None)
    
    if api_key and secret_key and api_key != 'YOUR_ALPACA_API_KEY_HERE':
        logging.info("Connecting to Alpaca to fetch volume data for liquidity sorting...")
        data_client = StockHistoricalDataClient(api_key, secret_key)
        
        # Fetch the last 7 days to get a reliable average trading volume
        start_dt_vol = datetime.now() - timedelta(days=7)
        chunk_size = 500
        volume_data = {}
        
        logging.info(f"Fetching volume data for {len(tickers)} tickers in chunks...")
        for i in range(0, len(tickers), chunk_size):
            chunk = tickers[i:i+chunk_size]
            req = StockBarsRequest(
                symbol_or_symbols=chunk,
                timeframe=TimeFrame.Day,
                start=start_dt_vol,
                feed=DataFeed.IEX
            )
            try:
                bars = data_client.get_stock_bars(req)
                if bars.df is not None and not bars.df.empty:
                    # Group by symbol and calculate average volume
                    avg_vols = bars.df.reset_index().groupby('symbol')['volume'].mean()
                    volume_data.update(avg_vols.to_dict())
            except Exception as e:
                logging.warning(f"Failed to fetch volume for a chunk: {e}")
        
        if volume_data:
            # Sort tickers by their average daily volume in descending order
            sorted_tickers = sorted(volume_data.keys(), key=lambda x: volume_data[x], reverse=True)
            
            # Cap at the top 500 most liquid stocks
            tickers = sorted_tickers[:500]
            logging.info(f"Successfully sorted by volume. Kept top {len(tickers)} most liquid stocks.")
        else:
            logging.warning("Volume fetch returned no data. Falling back to alphabetical cap.")
            tickers = tickers[:500]
    else:
        logging.warning("Alpaca keys missing. Falling back to alphabetical cap.")
        tickers = tickers[:500]

    logging.info(f"Downloading 7 months of data for {len(tickers)} assets...")
    start_dt = datetime.now() - timedelta(days=210)
    data = yf.download(tickers, start=start_dt, progress=False)['Close']
    
    # Drop assets with missing data
    data = data.dropna(axis=1)
    
    logging.info("Calculating Momentum and Volatility...")
    # Calculate 6-month momentum (Return over the lookback period)
    momentum = (data.iloc[-1] - data.iloc[-lookback_days]) / data.iloc[-lookback_days]
    
    # Calculate 6-month volatility (to penalize highly volatile trash stocks)
    daily_returns = data.pct_change().dropna()
    volatility = daily_returns.std() * np.sqrt(252)
    
    # Risk-Adjusted Momentum Score
    risk_adjusted_momentum = momentum / volatility
    
    # Rank the universe
    ranking_df = pd.DataFrame({
        'Momentum_Score': risk_adjusted_momentum,
        'Close_Price': data.iloc[-1]
    }).dropna().sort_values(by='Momentum_Score', ascending=False)
    
    # Select Top 10% (Longs) and Bottom 10% (Shorts)
    decile_size = int(len(ranking_df) * 0.10)
    
    longs = ranking_df.head(decile_size).copy()
    longs['Direction'] = 'LONG'
    
    shorts = ranking_df.tail(decile_size).copy()
    shorts['Direction'] = 'SHORT'
    
    target_portfolio = pd.concat([longs, shorts])
    
    # Save the target portfolio for the execution engine
    output_file = "cross_sectional_targets.csv"
    target_portfolio.to_csv(output_file)
    
    logging.info(f"\nSUCCESS! Target portfolio generated and saved to {output_file}")
    print("\n--- TOP 5 LONGS ---")
    print(longs.head(5)['Momentum_Score'])
    print("\n--- TOP 5 SHORTS ---")
    print(shorts.tail(5)['Momentum_Score'])

if __name__ == "__main__":
    calculate_cross_sectional_momentum()