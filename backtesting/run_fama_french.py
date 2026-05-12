"""
Fama-French 5-Factor Portfolio Analyzer - VERBOSE LOGGING EDITION
=================================================================
"""

import os
import sys
import logging
import pandas as pd
import statsmodels.api as sm
from datetime import datetime, timedelta

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

import config
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetPortfolioHistoryRequest

# Safely import Notifier
try:
    from core.notifier import TelegramNotifier
    notifier = TelegramNotifier()
except Exception:
    notifier = None

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_fama_french():
    logger.info("=== Starting Fama-French 5-Factor Analysis ===")

    # --- Pre-Flight Check: Libraries ---
    try:
        import pandas_datareader.data as web
        logger.info("Library Check: pandas_datareader successfully loaded.")
    except ImportError:
        logger.error("CRITICAL ERROR: 'pandas-datareader' is not installed!")
        logger.error("Please run: docker-compose exec quant_dashboard pip install pandas-datareader")
        if notifier: notifier.send_message("🚨 Fama-French Failed: Missing pandas-datareader library.")
        return

    # --- STEP 1: Fetch Portfolio Data ---
    try:
        logger.info("Step 1: Fetching live portfolio history from Alpaca...")
        api_key = getattr(config, 'ALPACA_API_KEY', os.getenv("ALPACA_API_KEY"))
        secret_key = getattr(config, 'ALPACA_SECRET_KEY', os.getenv("ALPACA_SECRET_KEY"))
        is_paper = getattr(config, 'ALPACA_PAPER', os.getenv("ALPACA_PAPER", "True")) == "True"

        client = TradingClient(api_key, secret_key, paper=is_paper)
        req = GetPortfolioHistoryRequest(period="1A", timeframe="1D")
        history = client.get_portfolio_history(req)

        if not history.timestamp or len(history.timestamp) < 5:
            logger.error("Not enough portfolio history to run a statistically significant regression.")
            if notifier: notifier.send_message("⚠️ Fama-French Failed: Not enough live portfolio history.")
            return

        df_port = pd.DataFrame({'timestamp': history.timestamp, 'equity': history.equity})
        df_port['Date'] = pd.to_datetime(df_port['timestamp'], unit='s').dt.date
        df_port['Date'] = pd.to_datetime(df_port['Date'])
        df_port.set_index('Date', inplace=True)
        
        # Convert equity curve into daily percentage returns
        df_port['Port_Return'] = df_port['equity'].pct_change() * 100 
        df_port.dropna(inplace=True)
        logger.info(f"Success! Loaded {len(df_port)} days of Alpaca portfolio returns.")

    except Exception as e:
        logger.error(f"Failed to fetch Alpaca portfolio history: {e}")
        return

    # --- STEP 2: Fetch Fama-French Factor Data ---
    try:
        logger.info("Step 2: Downloading 5-Factor Data from Kenneth French Data Library...")
        # FIX: Pull a wide historical range (last 5 years) instead of restricting to the live portfolio dates,
        # because the Kenneth French database has a 1-2 month publication lag!
        start_date_ff = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
        logger.info(f"Requesting massive data block starting from {start_date_ff}...")

        # Suppress the Pandas warning by explicitly loading the datareader
        import warnings
        warnings.simplefilter(action='ignore', category=FutureWarning)
        
        ff_dict = web.DataReader('F-F_Research_Data_5_Factors_2x3_daily', 'famafrench', start=start_date_ff)
        df_ff = ff_dict[0] # Extract the primary dataframe
        df_ff.index = pd.to_datetime(df_ff.index)
        
        latest_ff_date = df_ff.index.max().strftime('%Y-%m-%d')
        earliest_port_date = df_port.index.min().strftime('%Y-%m-%d')
        latest_port_date = df_port.index.max().strftime('%Y-%m-%d')
        
        logger.info(f"Success! Downloaded Fama-French data up to {latest_ff_date}.")
        logger.info(f"Your Live Portfolio data spans from {earliest_port_date} to {latest_port_date}.")
        
    except Exception as e:
        logger.error(f"Failed to download Fama-French data. The university website might be blocking the request: {e}")
        if notifier: notifier.send_message(f"⚠️ Fama-French Failed: Kenneth French Data Library connection rejected.\nError: {e}")
        return

    # --- STEP 3: Merge and Align Dates ---
    try:
        logger.info("Step 3: Aligning dates and merging datasets...")
        # Inner join ensures we only run regression on days where BOTH the market was open AND your bot traded
        df_merged = df_port[['Port_Return']].join(df_ff, how='inner').dropna()

        if len(df_merged) < 5:
            logger.error(f"Date mismatch! Overlapping days: {len(df_merged)}.")
            logger.error(f"🚨 THE KENNETH FRENCH DATA LAG: The university delays publishing factor data by 1 to 2 months.")
            logger.error(f"Because your live portfolio is brand new, its dates do not overlap with the latest available Fama-French data ({latest_ff_date}).")
            logger.error("You must run your bot longer (or paper trade longer) to build enough history to overlap with the delayed FF datasets.")
            if notifier: notifier.send_message(f"⚠️ <b>Fama-French Data Lag</b>\nThe university database has a 1-2 month publication delay. Your live portfolio is too new to overlap with their latest data ({latest_ff_date}). Keep the bot running to build more history!")
            return
            
        logger.info(f"Merge successful. Analyzable trading days: {len(df_merged)}.")
        
    except Exception as e:
        logger.error(f"Failed to merge datasets: {e}")
        return

    # --- STEP 4: Run OLS Regression ---
    try:
        logger.info("Step 4: Running Ordinary Least Squares (OLS) Regression...")
        # FF factors: Mkt-RF (Market Risk Premium), SMB (Size), HML (Value), RMW (Profitability), CMA (Investment)
        # Y (Dependent Variable) = Your Portfolio Excess Return
        Y = df_merged['Port_Return'] - df_merged['RF']
        X = df_merged[['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']]
        X = sm.add_constant(X) # Add the Alpha intercept!

        model = sm.OLS(Y, X).fit()
        alpha = model.params['const']
        p_value_alpha = model.pvalues['const']
        r_squared = model.rsquared

        logger.info("Regression mathematics completed successfully!")

    except Exception as e:
        logger.error(f"Math Error during OLS Regression: {e}")
        return

    # --- STEP 5: Output & Alert ---
    try:
        logger.info("Step 5: Formatting and sending results...")
        
        msg = f"📊 <b>Fama-French 5-Factor Analysis</b>\n"
        msg += f"<i>Analyzing last {len(df_merged)} trading days</i>\n\n"
        msg += f"<b>Daily Alpha:</b> {alpha:.4f}%\n"
        msg += f"<b>Annualized Alpha:</b> {alpha * 252:.2f}%\n"
        msg += f"<b>Market Beta (Mkt-RF):</b> {model.params['Mkt-RF']:.4f}\n"
        msg += f"<b>Size Factor (SMB):</b> {model.params['SMB']:.4f}\n"
        msg += f"<b>Value Factor (HML):</b> {model.params['HML']:.4f}\n"
        msg += f"<b>R-Squared:</b> {r_squared:.4f}\n\n"

        if p_value_alpha < 0.05:
            msg += "✅ <i>Alpha is statistically significant! (p < 0.05)</i>"
        else:
            msg += "⚠️ <i>Alpha is likely due to chance (p > 0.05).</i>"

        # Print cleanly to the console for you
        print("\n" + "="*45)
        print(msg.replace('<b>','').replace('</b>','').replace('<i>','').replace('</i>',''))
        print("="*45 + "\n")

        # Send to Telegram
        if notifier:
            notifier.send_message(msg)
            
        logger.info("Process completed perfectly.")

    except Exception as e:
        logger.error(f"Failed to output summary: {e}")

if __name__ == "__main__":
    run_fama_french()