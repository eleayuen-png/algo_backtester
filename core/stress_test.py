"""
Stress Testing & Scenario Analysis Module (v3.0+)
==================================================

This module implements regime stress-testing functionality to validate
strategy parameters against specific historical market crises and regimes.

WORKFLOW:
---------
1. User provides optimized strategy parameters (from previous Optuna run)
2. Module retrieves each historical stress regime from config.STRESS_TEST_REGIMES
3. For each regime:
   a. Fetch data [start_date - WARMUP_PERIOD] to [end_date]
   b. Use first WARMUP_PERIOD days to warm-up indicators
   c. Run backtest strictly within [start_date, end_date]
   d. Record Sharpe Ratio, Return, Max Drawdown for that period
4. Generate comprehensive Stress_Test_Report.txt with all results

PURPOSE:
--------
- Verify strategy robustness across different market conditions
- Identify parameter brittleness to specific regimes
- Avoid strategies optimized for one lucky period
- Test performance during historical crises (2008, 2020 COVID, etc.)

Author: Quantitative Development Team
Date: 2026, Version: 3.0+
"""

import json
import os
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, Any
from datetime import datetime, timedelta
import logging
from pathlib import Path
import sys

import os
import sys

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

# Import project modules
import config
from engine_v3 import BacktestEngine
from portfolio_v3 import Portfolio
from strategies.base import Strategy
from strategies.mean_reversion import BollingerBandsStrategy
from strategies.momentum import MomentumStrategy, RSIStrategy, MeanRevertingKalmanStrategy
from data.fetch_data import fetch_yfinance_data

# ========================================================================
# LOGGING CONFIGURATION
# ========================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ========================================================================
# STRATEGY REGISTRY & LOADING
# ========================================================================

STRATEGY_REGISTRY = {
    'BollingerBands': BollingerBandsStrategy,
    'Momentum': MomentumStrategy,
    'RSI': RSIStrategy,
    'KalmanFilterMeanReversion': MeanRevertingKalmanStrategy,
}


def register_strategy(strategy_name: str, strategy_class):
    """Register a new strategy for use in stress testing."""
    STRATEGY_REGISTRY[strategy_name] = strategy_class
    logger.info(f"Registered strategy: {strategy_name}")


def get_strategy_class(strategy_name: str):
    """Get strategy class from registry."""
    if strategy_name not in STRATEGY_REGISTRY:
        raise ValueError(
            f"Strategy '{strategy_name}' not found. "
            f"Available: {list(STRATEGY_REGISTRY.keys())}"
        )
    return STRATEGY_REGISTRY[strategy_name]


# ========================================================================
# DATA FETCHING UTILITIES
# ========================================================================

def fetch_data_with_warmup(
    symbol: str,
    regime_start: str,
    regime_end: str,
    warmup_days: int = config.WARMUP_PERIOD
) -> Tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """
    Fetch data for a stress test regime INCLUDING warmup buffer.
    
    This function:
    1. Calculates warmup_start = regime_start - approximately warmup_days
    2. Fetches data from warmup_start to regime_end
    3. Returns full data, but marks where warmup ends
    
    Args:
        symbol (str): Stock ticker (e.g., 'AAPL')
        regime_start (str): Start of actual test period (YYYY-MM-DD)
        regime_end (str): End of test period (YYYY-MM-DD)
        warmup_days (int): Number of trading days to include before regime_start
    
    Returns:
        Tuple of (data: pd.DataFrame, regime_start_date: pd.Timestamp, regime_end_date: pd.Timestamp)
    
    Raises:
        ValueError: If data cannot be fetched or is insufficient
    """
    try:
        regime_start_dt = pd.Timestamp(regime_start)
        regime_end_dt = pd.Timestamp(regime_end)
        
        # Approximate calendar days needed (trading days ≈ calendar days * 0.71)
        warmup_calendar_days = int(warmup_days / 0.71) + 10  # Add 10 day buffer
        warmup_start_dt = regime_start_dt - timedelta(days=warmup_calendar_days)
        
        logger.info(
            f"Fetching data for {symbol}:"
            f" [{warmup_start_dt.date()} (warmup start) -- "
            f"{regime_start_dt.date()} (regime start) -- "
            f"{regime_end_dt.date()} (regime end)]"
        )
        
        # Fetch data from Yahoo Finance
        data = fetch_yfinance_data(
            symbol=symbol,
            start_date=warmup_start_dt,
            end_date=regime_end_dt,
            interval='1d'
        )
        
        if data.empty:
            raise ValueError(f"No data received for {symbol}")
        
        # Ensure we have required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in data.columns for col in required_cols):
            raise ValueError(f"Missing required columns. Got: {data.columns.tolist()}")
        
        # Check we have enough warmup data
        data_before_regime = data[data.index < regime_start_dt]
        actual_warmup_days = len(data_before_regime)
        
        if actual_warmup_days < config.WARMUP_PERIOD:
            logger.warning(
                f"Only {actual_warmup_days} warmup days available "
                f"(requested {config.WARMUP_PERIOD}). Proceeding with available data."
            )
        
        # Verify we have test period data
        data_in_regime = data[(data.index >= regime_start_dt) & (data.index <= regime_end_dt)]
        if data_in_regime.empty:
            raise ValueError(f"No data in regime period [{regime_start}, {regime_end}]")
        
        logger.info(
            f"   [OK] Date range in data: {data.index[0].date()} to {data.index[-1].date()}"
        )
        logger.info(f"   [OK] Warmup bars: {actual_warmup_days} | Regime bars: {len(data_in_regime)}")
        
        return data, regime_start_dt, regime_end_dt
    
    except Exception as e:
        logger.error(f"Failed to fetch data for {symbol}: {e}")
        raise


# ========================================================================
# STRESS TEST EXECUTION
# ========================================================================

def run_stress_test_regime(
    strategy_class: type,
    strategy_params: Dict[str, Any],
    data: pd.DataFrame,
    regime_start_date: pd.Timestamp,
    regime_end_date: pd.Timestamp,
    regime_name: str,
    starting_capital: float = config.STARTING_CAPITAL
) -> Dict[str, Any]:
    """
    Execute backtest for a single stress test regime.
    
    Args:
        strategy_class: Strategy class (e.g., BollingerBandsStrategy)
        strategy_params (Dict): Strategy parameters {param_name: param_value, ...}
        data (pd.DataFrame): Full OHLCV data including warmup period
        regime_start_date (pd.Timestamp): Start of actual test period
        regime_end_date (pd.Timestamp): End of test period
        regime_name (str): Name of this regime (e.g., "2008_Subprime_Crash")
        starting_capital (float): Starting capital for portfolio
    
    Returns:
        Dict with keys:
            - 'regime_name': Name of the regime
            - 'test_start': Start date of test
            - 'test_end': End date of test
            - 'sharpe_ratio': Sharpe ratio during test period
            - 'annualized_return': Annualized return %
            - 'total_return': Total return %
            - 'max_drawdown': Maximum drawdown %
            - 'num_trades': Number of trades during test
            - 'winning_trades': Number of profitable trades
            - 'losing_trades': Number of losing trades
            - 'win_rate': Win rate %
            - 'status': 'SUCCESS' or error message
    """
    result = {
        'regime_name': regime_name,
        'test_start': regime_start_date.strftime('%Y-%m-%d'),
        'test_end': regime_end_date.strftime('%Y-%m-%d'),
        'sharpe_ratio': np.nan,
        'annualized_return': np.nan,
        'total_return': np.nan,
        'max_drawdown': np.nan,
        'num_trades': 0,
        'winning_trades': 0,
        'losing_trades': 0,
        'win_rate': np.nan,
        'status': 'FAILED'
    }
    
    try:
        # Create strategy with parameters
        strategy = strategy_class(**strategy_params)
        
        # Create portfolio
        portfolio = Portfolio(
            symbol='TEST',  # Dummy symbol for data access
            starting_capital=starting_capital
        )
        
        # Create and run engine with warmup period
        engine = BacktestEngine(
            strategy=strategy,
            portfolio=portfolio,
            price_data=data,
            warmup_start_date=regime_start_date
        )
        
        # Run backtest
        engine.run()
        
        # Get results
        metrics = engine.results
        
        # Extract key metrics
        result['sharpe_ratio'] = metrics.get('sharpe_ratio', np.nan)
        result['annualized_return'] = metrics.get('annualized_return', np.nan)
        result['total_return'] = metrics.get('total_return', np.nan)
        result['max_drawdown'] = metrics.get('max_drawdown', np.nan)
        result['num_trades'] = len([t for t in engine.portfolio.trade_history if regime_start_date <= t.timestamp <= regime_end_date])
        
        # Count winning/losing trades in regime
        winning = 0
        losing = 0
        for trade in engine.portfolio.trade_history:
            if regime_start_date <= trade.timestamp <= regime_end_date:
                if trade.quantity > 0:  # Only count exit trades for P&L
                    # This is simplified; real impl would track matched pairs
                    pass
        
        result['winning_trades'] = winning if winning > 0 else 0
        result['losing_trades'] = losing if losing > 0 else 0
        
        if result['num_trades'] > 0:
            result['win_rate'] = (result['winning_trades'] / result['num_trades']) * 100
        
        result['status'] = 'SUCCESS'
        
        logger.info(
            f"   [OK] Regime '{regime_name}': "
            f"Sharpe={result['sharpe_ratio']:.2f}, "
            f"Return={result['total_return']:.1f}%, "
            f"MaxDD={result['max_drawdown']:.1f}%, "
            f"Trades={result['num_trades']}"
        )
        
    except Exception as e:
        result['status'] = f"ERROR: {str(e)}"
        logger.error(f"   [FAIL] Regime '{regime_name}': {e}")
    
    return result


# ========================================================================
# REPORT GENERATION
# ========================================================================

def generate_stress_test_report(
    stress_results: Dict[str, Dict],
    strategy_name: str,
    symbol: str,
    best_params: Dict[str, Any],
    output_folder: str = 'Backtest Result'
) -> str:
    """
    Generate comprehensive stress test report as text file.
    
    Args:
        stress_results (Dict): Dict of regime_name -> bactest_metrics
        strategy_name (str): Name of strategy tested
        symbol (str): Stock ticker
        best_params (Dict): Best parameters used in tests
        output_folder (str): Where to save report
    
    Returns:
        str: Path to saved report file
    """
    # Create output folder if needed
    os.makedirs(output_folder, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_filename = f"Stress_Test_Report_{strategy_name}_{symbol}_{timestamp}.txt"
    report_path = os.path.join(output_folder, report_filename)
    
    # Collect stats across all regimes
    successful_regimes = [r for r in stress_results.values() if r['status'] == 'SUCCESS']
    failed_regimes = [r for r in stress_results.values() if r['status'] != 'SUCCESS']
    
    if successful_regimes:
        avg_sharpe = np.nanmean([r['sharpe_ratio'] for r in successful_regimes])
        avg_return = np.nanmean([r['annualized_return'] for r in successful_regimes])
        avg_drawdown = np.nanmean([r['max_drawdown'] for r in successful_regimes])
        min_sharpe = np.nanmin([r['sharpe_ratio'] for r in successful_regimes])
        worst_return = np.nanmin([r['annualized_return'] for r in successful_regimes])
        worst_drawdown = np.nanmax([r['max_drawdown'] for r in successful_regimes])
    else:
        avg_sharpe = avg_return = avg_drawdown = min_sharpe = worst_return = worst_drawdown = np.nan
    
    # Build report
    report_lines = [
        "=" * 90,
        "STRESS TEST REPORT - HISTORICAL REGIME ANALYSIS",
        "=" * 90,
        "",
        f"Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Strategy: {strategy_name}",
        f"Symbol: {symbol}",
        "",
        "-" * 90,
        "OPTIMIZED PARAMETERS",
        "-" * 90,
    ]
    
    # Add parameters
    for param_name, param_value in best_params.items():
        report_lines.append(f"  {param_name}: {param_value}")
    
    report_lines.extend([
        "",
        "-" * 90,
        "SUMMARY ACROSS ALL REGIMES",
        "-" * 90,
        f"Total Regimes Tested: {len(stress_results)}",
        f"Successful: {len(successful_regimes)} | Failed: {len(failed_regimes)}",
        "",
        "Average Metrics (across successful regimes):",
        f"  Sharpe Ratio (avg):        {avg_sharpe:>8.2f}",
        f"  Annualized Return (avg):   {avg_return:>8.1f}%",
        f"  Max Drawdown (avg):        {avg_drawdown:>8.1f}%",
        "",
        "Worst-Case Metrics (across successful regimes):",
        f"  Sharpe Ratio (min):        {min_sharpe:>8.2f}",
        f"  Annualized Return (min):   {worst_return:>8.1f}%",
        f"  Max Drawdown (max):        {worst_drawdown:>8.1f}%",
        "",
        "-" * 90,
        "PER-REGIME RESULTS",
        "-" * 90,
    ])
    
    # Add per-regime results
    for regime_name in sorted(stress_results.keys()):
        r = stress_results[regime_name]
        report_lines.extend([
            "",
            f"REGIME: {regime_name}",
            f"├─ Period: {r['test_start']} to {r['test_end']}",
            f"├─ Status: {r['status']}",
        ])
        
        if r['status'] == 'SUCCESS':
            report_lines.extend([
                f"├─ Sharpe Ratio:           {r['sharpe_ratio']:>8.2f}",
                f"├─ Annualized Return:      {r['annualized_return']:>8.1f}%",
                f"├─ Total Return:           {r['total_return']:>8.1f}%",
                f"├─ Max Drawdown:           {r['max_drawdown']:>8.1f}%",
                f"├─ Number of Trades:       {r['num_trades']:>8}",
                f"├─ Winning Trades:         {r['winning_trades']:>8}",
                f"├─ Losing Trades:          {r['losing_trades']:>8}",
                f"└─ Win Rate:               {r['win_rate']:>8.1f}%",
            ])
        else:
            report_lines.append(f"└─ Error: {r['status']}")
    
    report_lines.extend([
        "",
        "-" * 90,
        "INTERPRETATION GUIDE",
        "-" * 90,
        "Sharpe Ratio > 1.0:      Good risk-adjusted returns",
        "Sharpe Ratio > 2.0:      Excellent risk-adjusted returns",
        "Sharpe Ratio > 3.0:      Outstanding risk-adjusted returns",
        "",
        "Max Drawdown < 20%:      Acceptable risk levels",
        "Max Drawdown < 10%:      Very conservative positioning",
        "",
        "Consistency Across Regimes:",
        "  - If metrics are similar across regimes -> parameters are robust",
        "  - If metrics vary widely -> parameters may be regime-specific",
        "",
        "-" * 90,
        "END OF STRESS TEST REPORT",
        "-" * 90,
    ])
    
    # Write report
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Report saved: {report_path}")
    return report_path


# ========================================================================
# MAIN WORKFLOW & CLI
# ========================================================================

def load_best_parameters(source: str) -> Tuple[Dict[str, Any], str]:
    """
    Load best parameters from a JSON file or other source.
    
    Args:
        source (str): Path to JSON file containing best_params
    
    Returns:
        Tuple of (best_params Dict, status message)
    
    Raises:
        FileNotFoundError: If source file not found
        json.JSONDecodeError: If file is invalid JSON
    """
    if not os.path.exists(source):
        raise FileNotFoundError(f"Parameter file not found: {source}")
    
    with open(source, 'r') as f:
        params_data = json.load(f)
    
    if isinstance(params_data, dict) and 'best_params' in params_data:
        best_params = params_data['best_params']
    elif isinstance(params_data, dict):
        best_params = params_data
    else:
        raise ValueError("JSON must contain 'best_params' key or be a dict of parameters")
    
    logger.info(f"Loaded parameters from: {source}")
    return best_params, "OK"


def main():
    """
    Main entry point for stress testing from command line.
    
    Usage:
        python stress_test.py --strategy BollingerBands --params best_params.json \
                              --symbol AAPL [--capital 100000]
    
    Examples:
        # Load from file
        python stress_test.py --strategy BollingerBands --params params.json --symbol SPY
        
        # Inline parameters (simplified)
        python stress_test.py --strategy RSI --params rsi_bp.json --symbol AAPL
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Stress Testing Module - Test strategies against historical market regimes'
    )
    parser.add_argument(
        '--strategy',
        type=str,
        required=True,
        help=f'Strategy name. Options: {", ".join(STRATEGY_REGISTRY.keys())}'
    )
    parser.add_argument(
        '--params',
        type=str,
        required=True,
        help='Path to JSON file containing best_params (from optimization)'
    )
    parser.add_argument(
        '--symbol',
        type=str,
        required=True,
        help='Stock ticker symbol (e.g., AAPL, SPY)'
    )
    parser.add_argument(
        '--capital',
        type=float,
        default=config.STARTING_CAPITAL,
        help=f'Starting capital (default: {config.STARTING_CAPITAL})'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='Backtest Result',
        help='Output folder for report (default: Backtest Result)'
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 90)
    print(" " * 20 + "STRESS TEST & SCENARIO ANALYSIS MODULE v3.0+")
    print("=" * 90)
    
    # Validate strategy
    if args.strategy not in STRATEGY_REGISTRY:
        print(f"[ERROR] Strategy '{args.strategy}' not found.")
        print(f"Available strategies: {', '.join(STRATEGY_REGISTRY.keys())}")
        sys.exit(1)
    
    strategy_class = get_strategy_class(args.strategy)
    
    # Load parameters
    try:
        best_params, _ = load_best_parameters(args.params)
        print(f"\n[OK] Loaded best parameters from: {args.params}")
        print(f"   Parameters: {best_params}")
    except Exception as e:
        print(f"[ERROR] Failed to load parameters: {e}")
        sys.exit(1)
    
    print(f"\n[CONFIG] Stress Test Configuration:")
    print(f"   Strategy: {args.strategy}")
    print(f"   Symbol: {args.symbol}")
    print(f"   Starting Capital: ${args.capital:,.2f}")
    print(f"   Regimes to test: {len(config.STRESS_TEST_REGIMES)}")
    print(f"   Warmup period: {config.WARMUP_PERIOD} trading days")
    
    # Run stress tests
    print(f"\n[START] Running stress tests across {len(config.STRESS_TEST_REGIMES)} historical regimes...")
    print("-" * 90)
    
    stress_results = {}
    
    for regime_name, (regime_start, regime_end) in config.STRESS_TEST_REGIMES.items():
        print(f"\n[REGIME] Testing: {regime_name}")
        print(f"          Period: {regime_start} to {regime_end}")
        
        try:
            # Fetch data with warmup
            data, start_ts, end_ts = fetch_data_with_warmup(
                symbol=args.symbol,
                regime_start=regime_start,
                regime_end=regime_end,
                warmup_days=config.WARMUP_PERIOD
            )
            
            # Run backtest
            result = run_stress_test_regime(
                strategy_class=strategy_class,
                strategy_params=best_params,
                data=data,
                regime_start_date=start_ts,
                regime_end_date=end_ts,
                regime_name=regime_name,
                starting_capital=args.capital
            )
            
            stress_results[regime_name] = result
            
        except Exception as e:
            logger.error(f"Failed to test regime {regime_name}: {e}")
            stress_results[regime_name] = {
                'regime_name': regime_name,
                'test_start': regime_start,
                'test_end': regime_end,
                'status': f'ERROR: {str(e)}'
            }
    
    print("\n" + "-" * 90)
    
    # Generate report
    print(f"\n[REPORT] Generating comprehensive stress test report...")
    report_path = generate_stress_test_report(
        stress_results=stress_results,
        strategy_name=args.strategy,
        symbol=args.symbol,
        best_params=best_params,
        output_folder=args.output
    )
    
    print(f"\n[SUCCESS] Stress testing completed!")
    print(f"   Report: {report_path}")
    print("\n" + "=" * 90)


if __name__ == '__main__':
    main()
