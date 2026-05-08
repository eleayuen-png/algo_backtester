"""
Core Infrastructure & Persistence Layer
========================================
Centralized database, engine, portfolio management, and notifications.

This module provides the foundational building blocks used by all other packages.
"""

from .database import save_optimization_results, load_optimization_results
from .engine_v3 import BacktestEngine
from .notifier import notifier
from .portfolio_v3 import Portfolio
from .paths import (
    PROJECT_ROOT,
    ARTIFACTS_DIR,
    DATA_DIR,
    HMM_MODEL_EQUITIES,
    HMM_MODEL_CRYPTO,
    RF_META_MODEL,
    RF_META_MODEL_CRYPTO,
    TICKERS_EQUITIES,
    TICKERS_CRYPTO,
    ALL_TICKERS,
    ensure_paths_exist
)
from .telegram_listener import TelegramCommandCenter
from .portfolio_monitor import get_portfolio_summary

__all__ = [
    'save_optimization_results',
    'load_optimization_results',
    'BacktestEngine',
    'notifier',
    'Portfolio',
    'PROJECT_ROOT',
    'ARTIFACTS_DIR',
    'DATA_DIR',
    'HMM_MODEL_EQUITIES',
    'HMM_MODEL_CRYPTO',
    'RF_META_MODEL',
    'RF_META_MODEL_CRYPTO',
    'TICKERS_EQUITIES',
    'TICKERS_CRYPTO',
    'ALL_TICKERS',
    'ensure_paths_exist',
    'TelegramCommandCenter',
    'get_portfolio_summary'
]
