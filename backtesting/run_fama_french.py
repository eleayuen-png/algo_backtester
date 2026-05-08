"""
Fama-French Alpha Analyzer (Alpaca Upgrade)
===========================================
Reconstructs the daily equity curve of your live portfolio 
and regresses it against the Fama-French 5-Factor model to 
prove whether your returns are Alpha (Skill) or Beta (Luck).

CRITICAL FIX: Upgraded from yfinance to Alpaca Data API.
"""

import os
import sys
import json
import logging
import argparse
import ast
import pandas as pd
import numpy as np
import statsmodels.api as sm
import pandas_datareader.data as web
from datetime import datetime, timedelta

import os
import sys

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

# ✅ CLEAN ABSOLUTE IMPORTS (No sys.path.append hacks!)
import config
from core.notifier import notifier
from core.database import load_optimization_results
from core.engine_v3 import BacktestEngine
from core.portfolio_v3 import Portfolio
from core.paths import PROJECT_ROOT

# Alpaca Imports
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# Strategy Imports
from strategies.mean_reversion import BollingerBandsStrategy
from strategies.momentum import MomentumStrategy, RSIStrategy, MeanRevertingKalmanStrategy
from strategies.trend_following import DonchianBreakoutStrategy, MACDStrategy, KAMATrendStrategy
from strategies.ensemble_meta import RandomForestMetaStrategy, CryptoRandomForestMetaStrategy

# Reduce optuna/engine noise for a clean Fama-French output
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [PORTFOLIO ALPHA] %(message)s')
logger = logging.getLogger(__name__)
logging.getLogger("engine_v3").setLevel(logging.WARNING)

def download_historical_data(ticker: str, start_date: str, end_date: str, is_crypto: bool):
    """Fetches high-quality historical bars from Alpaca API to reconstruct portfolio."""
    try:
        api_key = getattr(config, 'ALPACA_API_KEY', None)
        secret_key = getattr(config, 'ALPACA_SECRET_KEY', None)
        
        if is_crypto:
            client = CryptoHistoricalDataClient(api_key, secret_key)
            formatted_ticker = ticker.replace("-", "/")
            req = CryptoBarsRequest(
                symbol_or_symbols=[formatted_ticker],
                timeframe=TimeFrame.Day,
                start=datetime.strptime(start_date, '%Y-%m-%d'),
                end=datetime.strptime(end_date, '%Y-%m-%d')
            )
            bars = client.get_crypto_bars(req)
        else:
            client = StockHistoricalDataClient(api_key, secret_key)
            req = StockBarsRequest(
                symbol_or_symbols=[ticker],
                timeframe=TimeFrame.Day,
                start=datetime.strptime(start_date, '%Y-%m-%d'),
                end=datetime.strptime(end_date, '%Y-%m-%d'),
                feed=DataFeed.IEX
            )
            bars = client.get_stock_bars(req)

        df = bars.df
        if df is None or df.empty:
            return None
            
        df = df.reset_index()
        df = df.rename(columns={'timestamp': 'Date', 'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume'})
        df.set_index('Date', inplace=True)
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        
        # Strip timezone so it merges perfectly with Fama-French dates
        df.index = df.index.tz_localize(None) 
        return df

    except Exception as e:
        logger.error(f"Alpaca Data Error for {ticker}: {e}")
        return None

def get_fama_french_factors(start_date, end_date):
    """Downloads the official Fama-French 5-Factor dataset from Kenneth French's library."""
    try:
        ff_dict = web.DataReader('F-F_Research_Data_5_Factors_2x3_daily', 'famafrench', start=start_date, end=end_date)
        ff_df = ff_dict[0]
        ff_df.index = pd.to_datetime(ff_df.index.astype(str))
        ff_df = ff_df / 100.0  # Convert percentages to decimals
        return ff_df
    except Exception as e:
        logger.error(f"Failed to fetch Fama-French data: {e}")
        return None

def get_strategy_class(name):
    """Maps database string names to actual Strategy Python Classes."""
    mapping = {
        "Bollinger Bands": BollingerBandsStrategy,
        "Momentum": MomentumStrategy,
        "RSI": RSIStrategy,
        "Kalman Mean Reversion": MeanRevertingKalmanStrategy,
        "Donchian Breakout": DonchianBreakoutStrategy,
        "MACD": MACDStrategy,
        "KAMA Trend": KAMATrendStrategy,
        "Ensemble AI": RandomForestMetaStrategy,
        "Crypto Meta AI": CryptoRandomForestMetaStrategy
    }
    return mapping.get(name)

def run_portfolio_alpha_analysis(telegram_mode=False, min_sharpe=1.5, crypto_mode=False):
    # 1. LOAD WINNERS FROM POSTGRESQL
    df = load_optimization_results(is_crypto=crypto_mode)
    
    if df.empty:
        msg = f"Could not find Optimization Results in Database (Crypto={crypto_mode})."
        logger.error(msg)
        if telegram_mode: notifier.send_message(f"🧪 <b>Fama-French Analysis:</b> {msg}")
        return

    sharpe_col = 'Test_Sharpe' if 'Test_Sharpe' in df.columns else 'Sharpe_Ratio'
    winners = df[df[sharpe_col] >= min_sharpe]
    
    if winners.empty:
        msg = f"No strategies met the minimum Sharpe threshold of {min_sharpe}."
        logger.warning(msg)
        if telegram_mode: notifier.send_message(f"🧪 <b>Fama-French Analysis:</b> {msg}")
        return

    logger.info(f"Analyzing {len(winners)} active strategies in the portfolio...")
    
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=2*365)).strftime('%Y-%m-%d')
    
    portfolio_returns = []

    # 2. RECONSTRUCT DAILY EQUITY CURVES
    for idx, row in winners.iterrows():
        ticker = row['Ticker']
        strat_name = row['Strategy']
        params = ast.literal_eval(row['Best_Parameters'])
        
        logger.info(f"[{idx+1}/{len(winners)}] Reconstructing daily returns for {ticker} ({strat_name})...")
        
        price_data = download_historical_data(ticker, start_date, end_date, crypto_mode)
        
        if price_data is None or price_data.empty:
            logger.warning(f"[{ticker}] Data download failed. Skipping this asset in portfolio analysis.")
            continue
            
        StratClass = get_strategy_class(strat_name)
        if not StratClass: 
            logger.warning(f"Strategy {strat_name} not found in mapping. Skipping.")
            continue
            
        strategy = StratClass(**params)
        portfolio = Portfolio(starting_cash=10000.0)
        
        # We run the engine silently to get the daily PnL
        engine = BacktestEngine(strategy=strategy, portfolio=portfolio, price_data=price_data)
        
        try:
            results = engine.run(symbol=ticker)
            daily_rets = results['daily_returns']
            daily_rets.name = f"{ticker}_{strat_name}"
            portfolio_returns.append(daily_rets)
        except Exception as e:
            logger.error(f"Engine failed for {ticker}: {e}")

    if not portfolio_returns:
        logger.error("Failed to generate any daily returns.")
        if telegram_mode: notifier.send_message("❌ Failed to generate any daily returns for analysis.")
        return

    # 3. AGGREGATE PORTFOLIO
    port_df = pd.concat(portfolio_returns, axis=1).fillna(0)
    port_df['Strategy_Return'] = port_df.mean(axis=1) # Equal weight across all strategies
    
    # 4. FETCH FAMA-FRENCH FACTORS
    ff_factors = get_fama_french_factors(start_date, end_date)
    if ff_factors is None:
        if telegram_mode: notifier.send_message("❌ Failed to fetch Fama-French Factor data.")
        return
        
    port_df.index = port_df.index.normalize()
    combined = port_df[['Strategy_Return']].join(ff_factors, how='inner').dropna()
    
    if combined.empty:
        logger.error("Data alignment failed between Portfolio Returns and Fama-French datasets.")
        return

    # 5. RUN THE REGRESSION (OLS)
    y = combined['Strategy_Return'] - combined['RF']
    X = combined[['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']]
    X = sm.add_constant(X)
    
    model = sm.OLS(y, X).fit()
    
    alpha = model.params['const']
    alpha_pvalue = model.pvalues['const']
    market_beta = model.params['Mkt-RF']
    adj_r2 = model.rsquared_adj
    
    # 6. SAVE TO DISK (For Streamlit Dashboard)
    metrics = {
        'alpha_daily': alpha,
        'alpha_pvalue': alpha_pvalue,
        'market_beta': market_beta,
        'smb_beta': model.params.get('SMB', 0),
        'hml_beta': model.params.get('HML', 0),
        'rmw_beta': model.params.get('RMW', 0),
        'cma_beta': model.params.get('CMA', 0),
        'r_squared': adj_r2,
        'strategies_analyzed': len(portfolio_returns),
        'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    suffix = "_crypto" if crypto_mode else ""
    with open(os.path.join(ROOT_DIR, 'module_5_infrastructure', f'portfolio_ff_metrics{suffix}.json'), 'w') as f:
        json.dump(metrics, f)
        
    combined[['Strategy_Return', 'Mkt-RF']].to_csv(os.path.join(ROOT_DIR, 'module_5_infrastructure', f'portfolio_ff_returns{suffix}.csv'))
    
    logger.info("Fama-French Analysis Complete. Files saved for Dashboard.")

    # 7. TELEGRAM NOTIFICATION
    if telegram_mode:
        verdict = "✅ <b>REAL SKILL (ALPHA)</b>" if alpha_pvalue < 0.05 and alpha > 0 else "⚠️ <b>POTENTIAL LUCK (BETA)</b>"
        sig_text = "(&lt; 0.05 Significant)" if alpha_pvalue < 0.05 else "(&gt; 0.05 Random)"
        
        msg = (
            f"🧪 <b>STRATEGY ALPHA TEST</b>\n"
            f"════════════════════════\n"
            f"<b>Verdict:</b> {verdict}\n\n"
            f"<b>Daily Alpha:</b> {alpha:.4%}\n"
            f"<b>P-Value:</b> {alpha_pvalue:.4f} {sig_text}\n"
            f"<b>Market Beta:</b> {market_beta:.2f}\n"
            f"<b>R-Squared:</b> {adj_r2:.2f}\n"
            f"════════════════════════\n"
            f"<i>Interpretation: A p-value &lt; 0.05 means there is a 95% chance this strategy is NOT luck.</i>"
        )
        notifier.send_message(msg)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--telegram', action='store_true', help='Send output to Telegram')
    parser.add_argument('--crypto', action='store_true', help='Analyze Crypto Database instead of Equities')
    args = parser.parse_args()
    
    run_portfolio_alpha_analysis(telegram_mode=args.telegram, crypto_mode=args.crypto)