import os
import sys
import warnings
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ✅ CLEAN ABSOLUTE IMPORTS (No sys.path.append hacks!)
import pandas as pd
import numpy as np
import optuna
from optuna.samplers import TPESampler

from core.engine_v3 import BacktestEngine
from core.portfolio_v3 import Portfolio
import config

# --- ABSOLUTE TOP: SILENCE ALL PARALLEL WORKER NOISE ---
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

@dataclass
class OptimizerConfig:
    n_trials: int = 50
    n_jobs: int = 1  # Default to stable sequential mode
    max_trade_count: int = 300
    min_trade_count: int = 5
    sampler_type: str = 'tpe'
    max_drawdown_limit: float = 0.15  # <-- SENIOR QUANT FIX: Add to config

@dataclass
class OptimizationResult:
    best_params: Dict[str, Any]
    best_value: float
    all_trials: pd.DataFrame
    test_metrics: Dict[str, float]
    overfitting_metrics: Dict[str, Any]

class BayesianOptimizer:
    def __init__(self, strategy_class, data: pd.DataFrame, config: OptimizerConfig, starting_capital: float = 100000.0):
        self.strategy_class = strategy_class
        self.data = data
        self.config = config
        self.starting_capital = starting_capital
        
        # Split data: 60% Train, 20% Val, 20% Test
        n = len(data)
        self.train_data = data.iloc[:int(n * 0.6)]
        self.val_data = data.iloc[int(n * 0.6):int(n * 0.8)]
        self.test_data = data.iloc[int(n * 0.8):]
        
        # Determine the ticker name for cleaner logging
        self.ticker_name = getattr(data, 'ticker', 'UNKNOWN')

    def objective(self, trial):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            # Get parameters from the specific strategy implementation
            params = self.sample_params(trial)
            
            # 1. Train/Validate on Validation Set
            strategy = self.strategy_class(**params)
            
            # --- SENIOR QUANT FIX: Pass the limit to Portfolio ---
            portfolio = Portfolio(
                starting_cash=self.starting_capital,
                max_drawdown_limit=self.config.max_drawdown_limit
            )
            
            # Prepend the last 50 days of training data as a "warm-up" buffer for the validation run
            warmup_data = self.train_data.tail(50)
            combined_val_data = pd.concat([warmup_data, self.val_data])
            
            engine = BacktestEngine(
                strategy=strategy,
                portfolio=portfolio,
                price_data=combined_val_data,
                warmup_start_date=self.val_data.index[0]
            )
            
            try:
                results = engine.run(symbol=f"OPT-{trial.number}")
                
                # Penalize strategies that don't trade enough or trade too much
                if results['num_trades'] < self.config.min_trade_count or results['num_trades'] > self.config.max_trade_count:
                    return -10.0
                    
                return results['sharpe_ratio']
            except Exception as e:
                logger.debug(f"Trial {trial.number} failed: {e}")
                return -10.0

    def sample_params(self, trial) -> Dict[str, Any]:
        """Must be implemented by subclasses"""
        raise NotImplementedError

    def run_optimization(self) -> OptimizationResult:
        sampler = TPESampler(seed=42) if self.config.sampler_type == 'tpe' else None
        study = optuna.create_study(direction="maximize", sampler=sampler)
        
        logger.info(f"Starting Bayesian Optimization for {self.ticker_name} (Trials: {self.config.n_trials}, Jobs: {self.config.n_jobs})")
        
        study.optimize(self.objective, n_trials=self.config.n_trials, n_jobs=self.config.n_jobs)
        
        # After optimization, run the BEST params on the BLIND TEST SET
        best_params = study.best_params
        
        # Final OOS Test Run
        test_strategy = self.strategy_class(**best_params)
        
        # --- SENIOR QUANT FIX: Pass the limit to Portfolio ---
        test_portfolio = Portfolio(
            starting_cash=self.starting_capital,
            max_drawdown_limit=self.config.max_drawdown_limit
        )
        
        # Warm up the test run with the end of validation data
        warmup_data = self.val_data.tail(50)
        combined_test_data = pd.concat([warmup_data, self.test_data])
        
        test_engine = BacktestEngine(
            strategy=test_strategy,
            portfolio=test_portfolio,
            price_data=combined_test_data,
            warmup_start_date=self.test_data.index[0]
        )
        
        test_results = test_engine.run(symbol=self.ticker_name)
        
        return OptimizationResult(
            best_params=best_params,
            best_value=study.best_value,
            all_trials=study.trials_dataframe(),
            test_metrics=test_engine.calculate_metrics(),
            overfitting_metrics={'is_overfitted': study.best_value > (test_results['sharpe_ratio'] * 2)}
        )

# --- SPECIFIC OPTIMIZER SUBCLASSES ---

class BollinerBandsBayesianOptimizer(BayesianOptimizer):
    def sample_params(self, trial):
        return {
            'period': trial.suggest_int('period', 10, 50),
            'std_dev_multiplier': trial.suggest_float('std_dev_multiplier', 1.5, 3.5)
        }

class MomentumBayesianOptimizer(BayesianOptimizer):
    def sample_params(self, trial):
        return {
            'lookback_period': trial.suggest_int('lookback_period', 5, 60),
            'threshold': trial.suggest_float('threshold', 0.005, 0.05)
        }

class RSIBayesianOptimizer(BayesianOptimizer):
    def sample_params(self, trial):
        return {
            'period': trial.suggest_int('period', 7, 28),
            'lower_threshold': trial.suggest_float('lower_threshold', 20, 40),
            'upper_threshold': trial.suggest_float('upper_threshold', 60, 80)
        }

class KalmanBayesianOptimizer(BayesianOptimizer):
    def sample_params(self, trial):
        return {
            'process_variance': trial.suggest_float('process_variance', 1e-5, 1e-2, log=True),
            'measurement_variance': trial.suggest_float('measurement_variance', 1e-3, 1e-1, log=True),
            'std_dev_threshold': trial.suggest_float('std_dev_threshold', 1.0, 3.0)
        }

class DonchianBayesianOptimizer(BayesianOptimizer):
    def sample_params(self, trial):
        return {
            'period': trial.suggest_int('period', 10, 100)
        }

class MACDBayesianOptimizer(BayesianOptimizer):
    def sample_params(self, trial):
        return {
            'fast_period': trial.suggest_int('fast_period', 8, 20),
            'slow_period': trial.suggest_int('slow_period', 21, 50),
            'signal_period': trial.suggest_int('signal_period', 7, 15)
        }

class RandomForestMetaBayesianOptimizer(BayesianOptimizer):
    def sample_params(self, trial):
        return {
            'confidence_threshold': trial.suggest_float('confidence_threshold', 0.51, 0.85)
        }

class PerfectOrderBayesianOptimizer(BayesianOptimizer):
    def sample_params(self, trial):
        return {
            'adx_threshold': trial.suggest_int('adx_threshold', 15, 35),
            'consecutive_bars': trial.suggest_int('consecutive_bars', 2, 8)
        }

# --- SENIOR QUANT FIX: KAMA OPTIMIZER & FACTORY ROUTER ---
class KAMABayesianOptimizer(BayesianOptimizer):
    def sample_params(self, trial):
        return {
            'fast_period': trial.suggest_int('fast_period', 5, 12),
            'mid_period': trial.suggest_int('mid_period', 13, 20),
            'slow_period': trial.suggest_int('slow_period', 21, 35)
        }

def create_optimizer(strategy_class, data: pd.DataFrame, config: OptimizerConfig, starting_capital: float = 100000.0) -> BayesianOptimizer:
    """Factory function to route a strategy to its specific Optuna param boundaries."""
    name = strategy_class.__name__
    
    optimizer_map = {
        "BollingerBandsStrategy": BollinerBandsBayesianOptimizer,
        "MomentumStrategy": MomentumBayesianOptimizer,
        "RSIStrategy": RSIBayesianOptimizer,
        "MeanRevertingKalmanStrategy": KalmanBayesianOptimizer,
        "DonchianBreakoutStrategy": DonchianBayesianOptimizer,
        "MACDStrategy": MACDBayesianOptimizer,
        "KAMATrendStrategy": KAMABayesianOptimizer,
        "RandomForestMetaStrategy": RandomForestMetaBayesianOptimizer,
        "CryptoRandomForestMetaStrategy": RandomForestMetaBayesianOptimizer,
    }
    
    OptClass = optimizer_map.get(name)
    if not OptClass:
        raise ValueError(f"No BayesianOptimizer mapped for strategy: {name}")
        
    return OptClass(strategy_class, data, config, starting_capital)