"""
Main US Equities Bayesian Backtester (v5.0)
===========================================
1. DATA: Uses Alpaca Stock Data API (Institutional Grade).
2. ENGINE: Bayesian Optimization via Optuna (TPE Sampler).
3. STORAGE: Saves directly to PostgreSQL Database (Persistence).
4. PATHS: Universal resolution for Docker containers.
"""

import sys
import os
import argparse
import pandas as pd
from datetime import datetime, timedelta
import logging
import warnings

from strategies.base import Strategy
from core.portfolio_v3 import Portfolio
import config

# Alpaca Data Imports
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# Silence noise
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

# ✅ CLEAN ABSOLUTE IMPORTS (No sys.path.append hacks!)
from core.database import save_optimization_results
from core.optimizer_v3 import create_optimizer, OptimizerConfig
from core.paths import TICKERS_EQUITIES, HMM_MODEL_EQUITIES, RF_META_MODEL

# Import Strategies
from strategies.mean_reversion import BollingerBandsStrategy
from strategies.momentum import MomentumStrategy, RSIStrategy, MeanRevertingKalmanStrategy
from strategies.trend_following import DonchianBreakoutStrategy, MACDStrategy, KAMATrendStrategy
from strategies.ensemble_meta import RandomForestMetaStrategy

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [EQUITY-OPT] %(message)s')
logger = logging.getLogger(__name__)

# Initialize Alpaca Client (Stocks)
data_client = StockHistoricalDataClient(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY)

def download_equity_data(ticker: str, start_date: str, end_date: str):
    """Fetches historical stock bars from Alpaca API."""
    try:
        request_params = StockBarsRequest(
            symbol_or_symbols=[ticker],
            timeframe=TimeFrame.Day,
            start=datetime.strptime(start_date, '%Y-%m-%d'),
            end=datetime.strptime(end_date, '%Y-%m-%d'),
            feed=DataFeed.IEX  # Alpaca Free Tier uses IEX feed
        )
        
        bars = data_client.get_stock_bars(request_params)
        df = bars.df
        
        if df is None or df.empty:
            return None
            
        # Clean MultiIndex and rename columns for Strategy Engine
        df = df.reset_index()
        df = df.rename(columns={
            'timestamp': 'Date',
            'open': 'Open',
            'high': 'High',
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        })
        df.set_index('Date', inplace=True)
        # Ensure we only have OHLCV
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        
        # Attach ticker name for the optimizer logger
        df.ticker = ticker
        return df

    except Exception as e:
        logger.error(f"Alpaca Data Error for {ticker}: {e}")
        return None

def setup_strategies(strategy_ids_str):
    """Maps command line IDs to actual Strategy classes."""
    strategy_dict = {
        '1': ("Bollinger Bands", BollingerBandsStrategy),
        '2': ("Momentum", MomentumStrategy),
        '3': ("RSI", RSIStrategy),
        '4': ("Kalman Mean Reversion", MeanRevertingKalmanStrategy),
        '5': ("Donchian Breakout", DonchianBreakoutStrategy),
        '6': ("MACD", MACDStrategy),
        '7': ("KAMA Trend", KAMATrendStrategy),
        '8': ("Ensemble AI", RandomForestMetaStrategy)
    }
    
    selected = []
    for sid in strategy_ids_str.split(','):
        sid = sid.strip()
        if sid in strategy_dict:
            selected.append(strategy_dict[sid])
    return selected

def main():
    parser = argparse.ArgumentParser(description='Institutional US Equities Backtester')
    parser.add_argument('--ticker', type=str, help='Single ticker (e.g. AAPL)')
    parser.add_argument('--ticker-file', type=str, help='Ticker list file')
    parser.add_argument('--strategies', type=str, required=True, help='IDs e.g. 1,2,3,4,5,6,7,8,9')
    parser.add_argument('--trials', type=int, default=50)
    parser.add_argument('--start', type=str)
    parser.add_argument('--end', type=str)
    args = parser.parse_args()

    # 1. Parse Tickers
    tickers = []
    if args.ticker:
        tickers.append(args.ticker.upper())
    if args.ticker_file:
        # Re-define ROOT_DIR dynamically to safely locate the data folder
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_path = os.path.join(root_dir, args.ticker_file)
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                tickers.extend([l.split('#')[0].strip().upper() for l in f if l.strip() and not l.startswith('#')])

    # 2. Setup Strategies
    active_strategies = setup_strategies(args.strategies)
    
    # 3. Optimization Config (Institutional Settings)
    optimizer_config = OptimizerConfig(
        n_trials=args.trials, 
        n_jobs=2,               # Prevent deadlocks, stable for Docker
        max_trade_count=300, 
        min_trade_count=5, 
        max_drawdown_limit=0.15 # Equity-specific 15% Killswitch
    )

    master_results = []
    end_date = args.end if args.end else datetime.now().strftime('%Y-%m-%d')
    start_date = args.start if args.start else (datetime.now() - timedelta(days=4*365)).strftime('%Y-%m-%d')

    # 4. Batch Loop
    for ticker in set(tickers):
        logger.info(f"--- Fetching Data: {ticker} ---")
        data = download_equity_data(ticker, start_date, end_date)
        
        if data is None:
            continue

        for strat_name, strat_class in active_strategies:
            logger.info(f"Optimizing {strat_name} for {ticker}...")
            try:
                optimizer = create_optimizer(strat_class, data, optimizer_config)
                result = optimizer.run_optimization()
                
                master_results.append({
                    'Ticker': ticker,
                    'Strategy': strat_name,
                    'Best_Parameters': str(result.best_params),
                    'Test_Sharpe': result.test_metrics.get('sharpe_ratio', 0),
                    'Test_Return': result.test_metrics.get('annualized_return', 0),
                    'Max_Drawdown': result.test_metrics.get('max_drawdown', 0),
                    'Num_Trades': result.test_metrics.get('num_trades', 0)
                })
            except Exception as e:
                logger.error(f"Skipping {strat_name} on {ticker}: {e}")

    # 5. Save to PostgreSQL Database
    if master_results:
        final_df = pd.DataFrame(master_results).sort_values(by='Test_Sharpe', ascending=False)
        # is_crypto=False 會將資料存入 optimization_equities 表
        save_optimization_results(final_df, is_crypto=False)
        logger.info(f"🚀 SUCCESS: {len(master_results)} results committed to PostgreSQL.")
    else:
        logger.warning("No successful optimizations to save.")

if __name__ == "__main__":
    main()