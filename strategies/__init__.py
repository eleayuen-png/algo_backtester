"""
Strategy Classes
================
Trading strategies for mean reversion, momentum, trend following, and ensemble models.

Each strategy inherits from base.Strategy and implements generate_signal() method.
"""

from .base import Strategy
from .mean_reversion import BollingerBandsStrategy
from .momentum import MomentumStrategy, RSIStrategy, MeanRevertingKalmanStrategy
from .trend_following import DonchianBreakoutStrategy, MACDStrategy, KAMATrendStrategy
from .ensemble_meta import RandomForestMetaStrategy

__all__ = [
    'Strategy',
    'BollingerBandsStrategy',
    'MomentumStrategy',
    'RSIStrategy',
    'MeanRevertingKalmanStrategy',
    'DonchianBreakoutStrategy',
    'MACDStrategy',
    'KAMATrendStrategy',
    'RandomForestMetaStrategy'
]
