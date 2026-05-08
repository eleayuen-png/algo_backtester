"""
Momentum and Advanced Strategies
================================

Refactored to be purely stateful.
"""

import numpy as np
import pandas as pd
from collections import deque
from .base import Strategy

class MomentumStrategy(Strategy):
    def __init__(self, lookback_period: int = 10, threshold: float = 0.01, name: str = "Momentum"):
        super().__init__(name=name, lookback_period=lookback_period, threshold=threshold)
        self.lookback_period = lookback_period
        self.threshold = threshold
        # STATE: Need period + 1 to calculate momentum
        self.prices = deque(maxlen=self.lookback_period + 1)
    
    def on_bar(self, bar: pd.Series) -> int:
        self.prices.append(bar['Close'])
        if len(self.prices) < self.lookback_period + 1:
            return 0
            
        momentum = (self.prices[-1] - self.prices[0]) / self.prices[0]
        
        if momentum > self.threshold:
            return 1
        elif momentum < -self.threshold:
            return -1
        return 0


class RSIStrategy(Strategy):
    def __init__(self, period: int = 14, lower_threshold: float = 30.0, upper_threshold: float = 70.0, name: str = "RSI"):
        super().__init__(name=name, period=period, lower_threshold=lower_threshold, upper_threshold=upper_threshold)
        self.period = period
        self.lower_threshold = lower_threshold
        self.upper_threshold = upper_threshold
        self.prices = deque(maxlen=self.period + 1)
        
    def on_bar(self, bar: pd.Series) -> int:
        self.prices.append(bar['Close'])
        if len(self.prices) < self.period + 1:
            return 0
            
        # Simplified iterative RSI over the deque window
        prices_array = pd.Series(self.prices)
        delta = prices_array.diff()
        gains = delta.clip(lower=0)
        losses = -delta.clip(upper=0)
        
        avg_gain = gains.ewm(span=self.period, adjust=False).mean().iloc[-1]
        avg_loss = losses.ewm(span=self.period, adjust=False).mean().iloc[-1]
        
        rs = avg_gain / avg_loss if avg_loss != 0 else np.inf
        rsi = 100 - (100 / (1 + rs))
        
        if rsi < self.lower_threshold:
            return 1
        elif rsi > self.upper_threshold:
            return -1
        return 0


class MeanRevertingKalmanStrategy(Strategy):
    def __init__(self, process_variance: float = 0.001, measurement_variance: float = 0.01, std_dev_threshold: float = 2.0, name: str = "Kalman Mean Revert"):
        super().__init__(name=name, process_variance=process_variance, measurement_variance=measurement_variance, std_dev_threshold=std_dev_threshold)
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.std_dev_threshold = std_dev_threshold
        
        # STATE: Tracked purely via scalars (O(1) memory and compute)
        self.x = None  # Estimated price
        self.p = 1.0   # Estimated uncertainty
        
    def on_bar(self, bar: pd.Series) -> int:
        price = bar['Close']
        
        # Initialize state on first bar
        if self.x is None:
            self.x = price
            return 0
            
        # Prediction Step
        x_pred = self.x
        p_pred = self.p + self.process_variance
        
        # Update Step
        k = p_pred / (p_pred + self.measurement_variance)
        self.x = x_pred + k * (price - x_pred)
        self.p = (1 - k) * p_pred
        
        # Signal Generation
        if self.p > 0:
            std = np.sqrt(self.p)
            deviation = (price - self.x) / std
            
            if deviation < -self.std_dev_threshold:
                return 1
            elif deviation > self.std_dev_threshold:
                return -1
        return 0
    
    