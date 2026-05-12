"""
Configuration Module for Algorithmic Backtester
================================================

This module centralizes all configurable parameters for the backtesting engine.
All constants should be defined here to ensure consistency across the system.

Author: Quantitative Development Team
Date: 2026
"""

import os

# --- SENIOR QUANT FIX: SECURE SECRET RETRIEVAL ---
# 我們使用 os.getenv() 從 Docker 注入的環境中抓取金鑰
# 如果抓不到，則回傳原本硬編碼的值 (或提示錯誤)

import os

# --- TELEGRAM CREDENTIALS ---
# 這裡使用 os.getenv，同時檢查有 _BOT 與沒有 _BOT 的版本以確保萬無一失
TELEGRAM_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN') or os.getenv('TELEGRAM_TOKEN')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID')

# --- ALPACA CREDENTIALS ---
ALPACA_API_KEY = os.getenv('ALPACA_API_KEY')
ALPACA_SECRET_KEY = os.getenv('ALPACA_SECRET_KEY')
ALPACA_BASE_URL = os.getenv('ALPACA_BASE_URL', 'https://paper-api.alpaca.markets')


# --- 偵測邏輯：讓錯誤訊息更清楚 ---
def validate_config():
    missing = []
    if not ALPACA_API_KEY: missing.append("ALPACA_API_KEY")
    if not TELEGRAM_TOKEN: missing.append("TELEGRAM_BOT_TOKEN")
    
    if missing:
        print(f"❌ 關鍵變數缺失: {', '.join(missing)}")
        print("請檢查 .env 檔案是否存在於 algo_backtester 目錄下，且 Docker 已正確載入。")
        return False
    return True

# ============================================================================
# PORTFOLIO CONFIGURATION
# ============================================================================

# Starting capital for the backtest (in base currency, typically USD)
STARTING_CAPITAL = 100_000.0

# Transaction fee as a percentage of the trade value (e.g., 0.001 = 0.1%)
TRANSACTION_FEE_RATE = 0.001

# Slippage as a percentage of the trade price (e.g., 0.0005 = 0.05%)
# This simulates the difference between expected and actual fill price
SLIPPAGE_RATE = 0.0005

# ============================================================================
# STRATEGY CONFIGURATION
# ============================================================================

# Bollinger Bands Strategy Parameters
BOLLINGER_PERIOD = 10           # Number of periods for moving average calculation
BOLLINGER_STD_DEV = 2.0         # Number of standard deviations for band width

# ============================================================================
# BACKTEST EXECUTION CONFIGURATION
# ============================================================================

# Risk-free rate for Sharpe Ratio calculation (as a decimal, e.g., 0.02 = 2%)
RISK_FREE_RATE = 0.0

# Trading frequency (e.g., 'D' for daily, 'H' for hourly)
TRADING_FREQUENCY = 'D'

# Number of periods per year for annualization (252 for daily, 252*6.5 for intraday, etc.)
PERIODS_PER_YEAR = 252

# ============================================================================
# WARM-UP PERIOD (LOOKBACK BUFFER) CONFIGURATION (v3.0)
# ============================================================================

# Warm-up period in trading days for indicator calculation
# This is the minimum number of historical data bars required BEFORE
# the actual OOS testing period begins.
# 
# The engine will:
# 1. Calculate indicators using this warm-up data
# 2. NOT count trades or P&L during this period
# 3. Start actual trade accounting on the first day AFTER warm-up
#
# Should be >= the longest indicator period used by any strategy:
# - Bollinger Bands: 10-20 days
# - RSI: 14 days
# - Kalman Filters: 10-50 days
# - Moving averages: 50-200 days
#
# Set to 100 to be safe for most strategies
WARMUP_PERIOD = 100

# ============================================================================
# STRESS TEST / SCENARIO ANALYSIS CONFIGURATION (NEW v3.0+)
# ============================================================================

# Historical market regimes and stress test scenarios
# Each tuple is (start_date, end_date) in YYYY-MM-DD format
# 
# These represent specific crisis periods or market regimes where we want to
# test strategy robustness. The engine will:
# 1. Fetch data for [start_date - WARMUP_PERIOD] to end_date
# 2. Use first WARMUP_PERIOD days for indicator calculation
# 3. Run backtest strictly on [start_date, end_date]
# 4. Report performance metrics for that specific crisis/regime
#
# Purpose: Validate that optimized parameters work across different market conditions
# NOT just on a single favorable period
STRESS_TEST_REGIMES = {
    "2008_Subprime_Crash": ("2007-10-09", "2009-03-09"),
    "2011_Debt_Ceiling_Crisis": ("2011-07-19", "2011-10-03"),
    "2015_China_Devaluation": ("2015-08-11", "2015-09-28"),
    "2018_Q4_Correction": ("2018-09-20", "2018-12-31"),
    "2020_COVID_Crash": ("2020-02-19", "2020-03-23"),
    "2020_Recovery": ("2020-03-24", "2020-06-30"),
    "2021_Tech_Bull_Run": ("2020-04-01", "2021-12-31"),
    "2022_Inflation_Correction": ("2021-11-08", "2022-09-30"),
}

# ============================================================================
# LOGGING AND DEBUG CONFIGURATION
# ============================================================================

# Enable verbose logging for debugging
VERBOSE_LOGGING = True

# Store trade history for post-analysis
STORE_TRADE_HISTORY = True

DB_USER = "quant_admin"
DB_PASS = "super_secure_password"
