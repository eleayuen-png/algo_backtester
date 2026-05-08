"""
Abstract Base Strategy Class
=============================

Refactored for Live Execution (Stateful Architecture)
"""

from abc import ABC, abstractmethod
import pandas as pd
from typing import Dict, Any
import pickle
import os
import logging

logger = logging.getLogger(__name__)

class Strategy(ABC):
    """
    Abstract Base Class for stateful trading strategies.
    """
    
    def __init__(self, name: str, **kwargs):
        self.name = name
        self.parameters = kwargs
        
    @abstractmethod
    def on_bar(self, bar: pd.Series) -> int:
        """
        Stateful signal generation.
        
        Called iteratively on each new bar. Must maintain its own 
        internal state (e.g., using collections.deque or scalar values).
        
        Args:
            bar (pd.Series): A single row of OHLCV data.
        
        Returns:
            int: 1 (LONG), -1 (SHORT), 0 (FLAT)
        """
        raise NotImplementedError(
            f"Strategy '{self.name}' must implement on_bar() method"
        )
    
    def save_state(self, filepath: str) -> None:
        """
        Persist the strategy's internal state to disk for live trading recovery.
        """
        try:
            with open(filepath, 'wb') as f:
                pickle.dump(self.__dict__, f)
            logger.debug(f"Strategy state saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save strategy state: {e}")

    def load_state(self, filepath: str) -> None:
        """
        Restore the strategy's internal state from disk.
        """
        # DAY 1 FIX: Check if the file actually exists before trying to open it
        if not os.path.exists(filepath):
            logger.warning(f"State file {filepath} not found. Starting fresh (Day 1).")
            return
            
        try:
            with open(filepath, 'rb') as f:
                state = pickle.load(f)
            self.__dict__.update(state)
            logger.info(f"Strategy state successfully restored from {filepath}")
        except Exception as e:
            logger.error(f"Failed to load strategy state: {e}")
            
    def get_parameters(self) -> Dict[str, Any]:
        return self.parameters.copy()
    
    def __repr__(self) -> str:
        params_str = ', '.join(f"{k}={v}" for k, v in self.parameters.items())
        return f"{self.__class__.__name__}(name='{self.name}', {params_str})"