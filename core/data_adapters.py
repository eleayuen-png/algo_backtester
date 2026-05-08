"""
Data Adapters & API Rate Limiting
=================================
Demonstrates institutional software architecture via Abstract Base Classes.
Decouples the core strategy engine from the specific data vendor.
Includes an intelligent throttler to respect Alpaca's Free Tier limits.
"""

import abc
import time
import logging
from typing import List
import pandas as pd

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
import config

logger = logging.getLogger(__name__)

class BaseDataFeed(abc.ABC):
    """Abstract Base Class defining the contract for all data feeds."""
    
    @abc.abstractmethod
    def fetch_historical_bars(self, tickers: List[str], start_date: str) -> pd.DataFrame:
        """Fetch OHLCV data. Must return a standardized Pandas DataFrame."""
        pass

class AlpacaFreeDataFeed(BaseDataFeed):
    """Alpaca implementation with built-in 200 calls/min rate limiting."""
    
    def __init__(self):
        api_key = getattr(config, 'ALPACA_API_KEY', None)
        secret_key = getattr(config, 'ALPACA_SECRET_KEY', None)
        if not api_key or api_key == 'YOUR_KEY':
            logger.error("Alpaca API keys missing from config.py.")
            
        self.client = StockHistoricalDataClient(api_key, secret_key)
        self.calls_this_minute = 0
        self.minute_start_time = time.time()
        
    def _enforce_rate_limit(self):
        """Intelligent throttler preventing 429 Too Many Requests errors."""
        self.calls_this_minute += 1
        
        # Free tier limit is 200/min. We buffer at 190 for safety.
        if self.calls_this_minute >= 190:
            elapsed = time.time() - self.minute_start_time
            if elapsed < 60.0:
                sleep_time = 60.0 - elapsed
                logger.warning(f"API Rate Limit approaching. Sleeping for {sleep_time:.1f}s...")
                time.sleep(sleep_time)
                
            # Reset the counter
            self.calls_this_minute = 0
            self.minute_start_time = time.time()

    def fetch_historical_bars(self, tickers: List[str], start_date: str) -> pd.DataFrame:
        all_bars = []
        chunk_size = 100 # Alpaca max symbols per request
        
        for i in range(0, len(tickers), chunk_size):
            self._enforce_rate_limit() # <--- RATE LIMIT CHECK
            
            chunk = tickers[i:i+chunk_size]
            req = StockBarsRequest(
                symbol_or_symbols=chunk,
                timeframe=TimeFrame.Day,
                start=pd.to_datetime(start_date),
                feed=DataFeed.IEX # Mandatory for Free Tier
            )
            
            try:
                bars = self.client.get_stock_bars(req)
                if bars.df is not None and not bars.df.empty:
                    all_bars.append(bars.df)
            except Exception as e:
                logger.error(f"Alpaca API fetch failed for chunk: {e}")
                
        if not all_bars:
            return pd.DataFrame()
            
        return pd.concat(all_bars)