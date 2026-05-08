import pytest
import sys
import os

# --- PATH RESOLUTION ---
# Ensure Pytest can find our modules regardless of where we run the command
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, 'module_3_allocation'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'module_5_infrastructure'))

from module_3_allocation.portfolio_v3 import Portfolio
from module_5_infrastructure.live_trader import PortfolioRiskManager

def test_portfolio_initialization():
    """Test that the portfolio initializes with correct default values."""
    port = Portfolio(starting_cash=100000.0, max_drawdown_limit=0.15)
    assert port.cash == 100000.0
    assert len(port.positions) == 0
    assert port.max_drawdown_limit == 0.15

def test_fractional_crypto_execution():
    """Test that the portfolio correctly processes fractional quantities (Crypto Fix)."""
    # Initialize with $100k, zero fees/slippage for clean math
    port = Portfolio(starting_cash=100000.0, transaction_fee_rate=0.0, slippage_rate=0.0)
    
    # Execute a fractional trade: Buy 0.5 BTC at $60,000
    success, msg = port.execute_trade(symbol="BTC/USD", quantity=0.5, price=60000.0)
    
    assert success is True
    assert "BTC/USD" in port.positions
    assert port.positions["BTC/USD"].quantity == 0.5
    # Cash should be mathematically deducted: $100,000 - $30,000 = $70,000
    assert port.cash == 70000.0

def test_dynamic_risk_killswitch():
    """Test that the Risk Manager correctly triggers at parameterized thresholds."""
    # --- Test 1: Equities Limit (15%) ---
    eq_risk = PortfolioRiskManager(max_drawdown_pct=0.15)
    eq_risk.peak_equity = 100000.0
    
    # 10% drop -> Should survive (Return False)
    assert eq_risk.check_killswitch(current_equity=90000.0) is False
    # 16% drop -> Should TRIGGER KILLSWITCH (Return True)
    assert eq_risk.check_killswitch(current_equity=84000.0) is True

    # --- Test 2: Crypto Limit (35%) ---
    crypto_risk = PortfolioRiskManager(max_drawdown_pct=0.35)
    crypto_risk.peak_equity = 100000.0
    
    # 20% drop (normal for crypto) -> Should survive
    assert crypto_risk.check_killswitch(current_equity=80000.0) is False
    # 40% drop -> Should TRIGGER KILLSWITCH
    assert crypto_risk.check_killswitch(current_equity=60000.0) is True

def test_max_gross_exposure_rejection():
    """Test that the Risk Manager rejects trades that exceed leverage limits."""
    risk = PortfolioRiskManager(max_gross_exposure=1.0) # Strictly 100% Cash, No Margin
    
    total_equity = 100000.0
    current_exposure = 90000.0 # We are currently 90% invested
    
    # Try to buy $20,000 more (Projected exposure = 110%)
    order_value = 20000.0
    
    # The system MUST reject this order
    is_valid = risk.validate_order(order_value, current_exposure, total_equity)
    assert is_valid is False
    