"""
Mean Reversion Strategies
==========================

Refactored to be purely stateful for live market execution.
"""

import numpy as np
import pandas as pd
from collections import deque
from .base import Strategy

class BollingerBandsStrategy(Strategy):
    """
    Stateful Bollinger Bands Strategy.
    """
    
    def __init__(
        self, 
        period: int = 20, 
        std_dev_multiplier: float = 2.0,
        name: str = "BollingerBands"
    ):
        super().__init__(
            name=name,
            period=period,
            std_dev_multiplier=std_dev_multiplier
        )
        self.period = period
        self.std_dev_multiplier = std_dev_multiplier
        
        # STATE: Circular buffer to hold exactly `period` prices
        self.prices = deque(maxlen=self.period)
    
    def on_bar(self, bar: pd.Series) -> int:
        """
        Iterative signal generation.
        """
        close_price = bar['Close']
        
        # Update state
        self.prices.append(close_price)
        
        # Wait for warm-up
        if len(self.prices) < self.period:
            return 0
            
        # Calculate indicators dynamically on the current state
        mean = np.mean(self.prices)
        std_dev = np.std(self.prices, ddof=1)
        
        upper_band = mean + (self.std_dev_multiplier * std_dev)
        lower_band = mean - (self.std_dev_multiplier * std_dev)
        
        # Generate signal
        if close_price >= upper_band:
            return -1  # Overbought -> SHORT
        elif close_price <= lower_band:
            return 1   # Oversold -> LONG
        else:
            return 0   # Neutral
        
        