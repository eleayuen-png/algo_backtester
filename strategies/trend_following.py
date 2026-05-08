"""
Trend Following & Breakout Strategies
=====================================
Designed to capture massive, prolonged directional market moves.
Fully stateful for live execution.
"""

import numpy as np
import pandas as pd
from collections import deque
import ta  # <-- NEW IMPORT FOR ADX
from .base import Strategy

class DonchianBreakoutStrategy(Strategy):
    """
    Buys when price breaks the N-day high. Sells when it breaks the N-day low.
    Excellent for Crypto and high-growth Tech stocks.
    """
    def __init__(self, period: int = 20, name: str = "Donchian Breakout"):
        super().__init__(name=name, period=period)
        self.period = period
        # STATE: Track the highs and lows
        self.highs = deque(maxlen=self.period)
        self.lows = deque(maxlen=self.period)
        
    def on_bar(self, bar: pd.Series) -> int:
        close_price = bar['Close']
        high_price = bar['High']
        low_price = bar['Low']
        
        # We must check signals BEFORE adding today's price to the deque,
        # otherwise today's high will always be the highest high!
        if len(self.highs) == self.period:
            highest_high = max(self.highs)
            lowest_low = min(self.lows)
            
            self.highs.append(high_price)
            self.lows.append(low_price)
            
            if close_price > highest_high:
                return 1   # Breakout -> LONG
            elif close_price < lowest_low:
                return -1  # Breakdown -> SHORT
            return 0
        else:
            self.highs.append(high_price)
            self.lows.append(low_price)
            return 0


class MACDStrategy(Strategy):
    """
    Moving Average Convergence Divergence.
    Classic momentum/trend indicator using EMAs.
    """
    def __init__(self, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9, name: str = "MACD"):
        super().__init__(name=name, fast_period=fast_period, slow_period=slow_period, signal_period=signal_period)
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        
        # STATE: Need enough history to calculate EMAs accurately
        self.prices = deque(maxlen=self.slow_period * 3)
        
    def on_bar(self, bar: pd.Series) -> int:
        self.prices.append(bar['Close'])
        
        if len(self.prices) < self.slow_period * 2:
            return 0
            
        # Convert deque to series for easy EMA calculation
        s = pd.Series(self.prices)
        
        fast_ema = s.ewm(span=self.fast_period, adjust=False).mean()
        slow_ema = s.ewm(span=self.slow_period, adjust=False).mean()
        
        macd_line = fast_ema - slow_ema
        signal_line = macd_line.ewm(span=self.signal_period, adjust=False).mean()
        
        # We need the last two points to detect a CROSSOVER
        macd_today = macd_line.iloc[-1]
        macd_yest = macd_line.iloc[-2]
        sig_today = signal_line.iloc[-1]
        sig_yest = signal_line.iloc[-2]
        
        # Bullish Crossover (MACD crosses ABOVE Signal Line)
        if macd_today > sig_today and macd_yest <= sig_yest:
            return 1
            
        # Bearish Crossover (MACD crosses BELOW Signal Line)
        elif macd_today < sig_today and macd_yest >= sig_yest:
            return -1
            
        return 0

# --- SENIOR QUANT FIX: KAUFMAN'S ADAPTIVE MOVING AVERAGE (KAMA) ---
class KAMATrendStrategy(Strategy):
    """
    Advanced Trend Confirmation utilizing KAMA to eliminate mathematical lag.
    Remains flat during choppy noise, but accelerates instantly during breakouts.
    """
    def __init__(self, fast_period: int = 8, mid_period: int = 13, slow_period: int = 21, name: str = "KAMA Trend"):
        super().__init__(name=name, fast_period=fast_period, mid_period=mid_period, slow_period=slow_period)
        self.fast_period = fast_period
        self.mid_period = mid_period
        self.slow_period = slow_period
        
        # STATE: KAMA needs a decent buffer to calculate the efficiency ratio properly
        self.max_len = 50 
        self.closes = deque(maxlen=self.max_len)
        
    def on_bar(self, bar: pd.Series) -> int:
        self.closes.append(bar['Close'])
        
        # Wait for warmup
        if len(self.closes) < self.max_len:
            return 0
            
        s_close = pd.Series(list(self.closes))
        
        # Calculate KAMA using the 'ta' library
        kama_fast = ta.momentum.KAMAIndicator(s_close, window=self.fast_period).kama().iloc[-1]
        kama_mid = ta.momentum.KAMAIndicator(s_close, window=self.mid_period).kama().iloc[-1]
        kama_slow = ta.momentum.KAMAIndicator(s_close, window=self.slow_period).kama().iloc[-1]
        
        if pd.isna(kama_fast) or pd.isna(kama_mid) or pd.isna(kama_slow):
            return 0
            
        # Trend Confirmation Alignment
        if kama_fast > kama_mid > kama_slow:
            return 1
        elif kama_fast < kama_mid < kama_slow:
            return -1
            
        return 0