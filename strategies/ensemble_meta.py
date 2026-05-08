"""
Ensemble Machine Learning Meta-Strategy
=======================================
Calculates raw indicator values (RSI, Bollinger, MACD) and feeds them 
into a pre-trained Random Forest model to predict the next day's direction.
"""

import numpy as np
import pandas as pd
from collections import deque
import pickle
import os
import json # <-- NEW IMPORT
import logging
from .base import Strategy

logger = logging.getLogger(__name__)

class RandomForestMetaStrategy(Strategy):
    def __init__(self, confidence_threshold: float = 0.55, name: str = "Random Forest Meta"):
        super().__init__(name=name, confidence_threshold=confidence_threshold)
        self.confidence_threshold = confidence_threshold
        self.prices = deque(maxlen=40)
        self.model = None
        self._load_model()
        
    def _load_model(self):
        try:
            model_path = os.path.join(os.path.dirname(__file__), '..', 'rf_meta_model.pkl')
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                logger.info("Random Forest Meta-Model loaded successfully.")
        except Exception as e:
            logger.error(f"Could not load Random Forest model: {e}")

    def on_bar(self, bar: pd.Series) -> int:
        self.prices.append(bar['Close'])
        
        # Need at least 35 days of history to calculate 26-day MACD and 20-day BB securely
        if len(self.prices) < 35 or self.model is None:
            return 0
            
        s = pd.Series(self.prices)
        
        # 1. Calc RSI (14)
        delta = s.diff()
        gains = delta.clip(lower=0)
        losses = -delta.clip(upper=0)
        avg_gain = gains.ewm(span=14, adjust=False).mean().iloc[-1]
        avg_loss = losses.ewm(span=14, adjust=False).mean().iloc[-1]
        rs = avg_gain / avg_loss if avg_loss != 0 else np.inf
        rsi = 100 - (100 / (1 + rs))
        
        # 2. Calc Bollinger Z-Score (20)
        window = s.iloc[-20:]
        bb_mean = window.mean()
        bb_std = window.std()
        z_score = (s.iloc[-1] - bb_mean) / bb_std if bb_std != 0 else 0
        
        # 3. Calc MACD (12, 26)
        fast_ema = s.ewm(span=12, adjust=False).mean().iloc[-1]
        slow_ema = s.ewm(span=26, adjust=False).mean().iloc[-1]
        macd = fast_ema - slow_ema
        
        # 4. Calc Fractional Differencing (d=0.4, window=20)
        window_size = 20
        if len(s) >= window_size:
            weights = [1.0]
            for k in range(1, window_size):
                weights.append(-weights[-1] * (0.4 - k + 1) / k)
            weights = np.array(weights[::-1])
            frac_diff = np.sum(weights * s.iloc[-window_size:].values)
        else:
            frac_diff = 0.0
        
        # Create Feature Vector
        features = pd.DataFrame({'RSI': [rsi], 'BB_Z': [z_score], 'MACD': [macd], 'Frac_Diff': [frac_diff]})
        
        # Ask the AI to Predict
        prediction = self.model.predict(features)[0]
        confidence = self.model.predict_proba(features)[0].max()
        
        # Only trade if the AI is highly confident (optimized by Optuna)
        if confidence > self.confidence_threshold:
            if prediction == 1:
                return 1
            elif prediction == -1:
                return -1
                
        return 0

class CryptoRandomForestMetaStrategy(RandomForestMetaStrategy):
    """
    Subclass specifically for cryptocurrency. Loads the crypto-trained 
    Random Forest model instead of the Equities model.
    UPGRADE: Incorporates Live Order Book Microstructure (CVD).
    """
    def __init__(self, confidence_threshold: float = 0.55, name: str = "Crypto Random Forest Meta"):
        super().__init__(confidence_threshold=confidence_threshold, name=name)
        self.symbol = None # Will be set during iteration

    def _load_model(self):
        try:
            model_path = os.path.join(os.path.dirname(__file__), '..', 'rf_meta_model_crypto.pkl')
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                logger.info("Crypto Random Forest Meta-Model loaded successfully.")
        except Exception as e:
            logger.error(f"Could not load Crypto Random Forest model: {e}")

    # --- SENIOR QUANT UPGRADE: INGEST CVD DATA ---
    def on_bar(self, bar: pd.Series) -> int:
        # Get the base signal from the AI model
        base_signal = super().on_bar(bar)
        
        if base_signal == 0:
            return 0
            
        # If the AI wants to trade, verify with the Order Book Microstructure
        cvd_state_file = "cvd_live_state.json"
        if os.path.exists(cvd_state_file):
            try:
                with open(cvd_state_file, 'r') as f:
                    cvd_data = json.load(f)
                
                # We need to map the ticker (e.g., BTC-USD to BTC/USD format if needed)
                # For safety, let's just sum all CVD if we can't map the exact symbol, 
                # or check the specific key.
                btc_cvd = cvd_data.get("BTC/USD", {}).get("cvd", 0.0)
                
                # MICROSTRUCTURE VETO LOGIC
                # If AI wants to go LONG, but CVD is heavily negative (hidden selling)
                if base_signal == 1 and btc_cvd < -10.0:
                    logger.warning("CVD VETO: Blocked LONG. Order book shows hidden institutional selling.")
                    return 0
                    
            except Exception as e:
                logger.debug(f"Could not read CVD state: {e}")
                
        return base_signal