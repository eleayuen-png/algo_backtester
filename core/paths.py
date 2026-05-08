"""
Path Resolution Module
====================
Centralized path management for artifacts, data, and outputs.
Ensures all paths work from any execution context (Docker, local, tests).

This eliminates the need for os.path.join() calls throughout the codebase.
"""

import os

# ============================================================
# PROJECT ROOT DETECTION
# ============================================================
# Works from any execution context:
# - Local: python backtesting/run_equities_opt.py
# - Docker: python backtesting/run_equities_opt.py
# - Tests: pytest tests/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# CORE DIRECTORIES
# ============================================================
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, 'artifacts')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
STATES_DIR = os.path.join(PROJECT_ROOT, 'states')
STATES_CRYPTO_DIR = os.path.join(PROJECT_ROOT, 'states_crypto')

# Create directories if they don't exist
for directory in [ARTIFACTS_DIR, DATA_DIR, STATES_DIR, STATES_CRYPTO_DIR]:
    os.makedirs(directory, exist_ok=True)

# ============================================================
# ML MODEL PATHS
# ============================================================
# Hidden Markov Models (Regime Detection)
HMM_MODEL_EQUITIES = os.path.join(ARTIFACTS_DIR, 'hmm_model.pkl')
HMM_MODEL_CRYPTO = os.path.join(ARTIFACTS_DIR, 'hmm_model_crypto.pkl')

# Random Forest Meta-Labelers (Signal Confidence)
RF_META_MODEL = os.path.join(ARTIFACTS_DIR, 'rf_meta_model.pkl')
RF_META_MODEL_CRYPTO = os.path.join(ARTIFACTS_DIR, 'rf_meta_model_crypto.pkl')

# ============================================================
# DATA FILES
# ============================================================
TICKERS_EQUITIES = os.path.join(DATA_DIR, 'tickers.txt')
TICKERS_CRYPTO = os.path.join(DATA_DIR, 'crypto_tickers.txt')
ALL_TICKERS = os.path.join(DATA_DIR, 'all_us_tickers.txt')
CROSS_SECTION_TARGETS = os.path.join(DATA_DIR, 'cross_sectional_targets.csv')

# ============================================================
# CHART & METRIC OUTPUTS
# ============================================================
HRP_WEIGHTS_CHART = os.path.join(ARTIFACTS_DIR, 'hrp_weights.csv')
FF_METRICS_CHART = os.path.join(ARTIFACTS_DIR, 'portfolio_ff_metrics.json')
FF_RETURNS_CHART = os.path.join(ARTIFACTS_DIR, 'portfolio_ff_returns.csv')
REGIME_PLOT = os.path.join(ARTIFACTS_DIR, 'regime_plot.png')
FEATURE_IMPORTANCE_EQUITIES = os.path.join(ARTIFACTS_DIR, 'rf_feature_importance.png')
FEATURE_IMPORTANCE_CRYPTO = os.path.join(ARTIFACTS_DIR, 'rf_feature_importance_crypto.png')

# ============================================================
# CONFIG FILES (Examples)
# ============================================================
PARAMS_BOLLINGER = os.path.join(ARTIFACTS_DIR, 'example_params_bollinger.json')
PARAMS_MOMENTUM = os.path.join(ARTIFACTS_DIR, 'example_params_momentum.json')
PARAMS_RSI = os.path.join(ARTIFACTS_DIR, 'example_params_rsi.json')

# ============================================================
# STATE MANAGEMENT (JSON)
# ============================================================
CVD_STATE_FILE = os.path.join(STATES_DIR, 'cvd_live_state.json')
MACRO_STATE_FILE = os.path.join(STATES_DIR, 'macro_state.json')
PORTFOLIO_FF_METRICS_CRYPTO = os.path.join(STATES_CRYPTO_DIR, 'portfolio_ff_metrics_crypto.json')
PORTFOLIO_FF_RETURNS_CRYPTO = os.path.join(STATES_CRYPTO_DIR, 'portfolio_ff_returns_crypto.csv')

def ensure_paths_exist():
    """Creates all required directories if they don't exist."""
    for directory in [ARTIFACTS_DIR, DATA_DIR, STATES_DIR, STATES_CRYPTO_DIR]:
        os.makedirs(directory, exist_ok=True)

# Ensure paths exist on module import
ensure_paths_exist()
