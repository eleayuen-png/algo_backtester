"""
Portfolio Management Module v3.0
=================================

Enhanced for Live Market Integration.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
import config

logger = logging.getLogger(__name__)

class Trade:
    def __init__(self, symbol: str, quantity: int, price: float, timestamp: pd.Timestamp, commission_fee: float, slippage_cost: float):
        self.symbol = symbol
        self.quantity = quantity
        self.price = price
        self.timestamp = timestamp
        self.commission_fee = commission_fee
        self.slippage_cost = slippage_cost
        
        self.total_trade_value = abs(quantity) * price
        self.total_cost = commission_fee + (slippage_cost * abs(quantity))
        
        if quantity > 0:
            self.executed_price = price + slippage_cost
        else:
            self.executed_price = price - slippage_cost
            
    def __repr__(self) -> str:
        side = "BUY" if self.quantity > 0 else "SELL"
        return f"Trade({side} {abs(self.quantity)} {self.symbol} @ ${self.executed_price:.2f})"


class Position:
    def __init__(self, symbol: str, quantity: int = 0, avg_entry_price: float = 0.0):
        self.symbol = symbol
        self.quantity = quantity
        self.avg_entry_price = avg_entry_price
        self.entry_value = avg_entry_price * quantity if quantity != 0 else 0.0
    
    def add_quantity(self, quantity: int, price: float) -> None:
        if quantity == 0:
            return
        
        if (self.quantity > 0 and quantity > 0) or (self.quantity < 0 and quantity < 0):
            total_quantity = self.quantity + quantity
            total_value = (self.avg_entry_price * self.quantity) + (price * quantity)
            self.avg_entry_price = total_value / total_quantity
            self.quantity = total_quantity
        else:
            if abs(quantity) >= abs(self.quantity):
                self.quantity = self.quantity + quantity
                if self.quantity != 0:
                    self.avg_entry_price = price
                else:
                    self.avg_entry_price = 0.0
            else:
                self.quantity += quantity
        self.entry_value = self.avg_entry_price * self.quantity
    
    def get_market_value(self, current_price: float) -> float:
        return self.quantity * current_price
    
    def get_unrealized_pnl(self, current_price: float) -> float:
        return self.get_market_value(current_price) - self.entry_value
    
    def is_closed(self) -> bool:
        return self.quantity == 0


class Portfolio:
    def __init__(
        self,
        starting_cash: float = config.STARTING_CAPITAL,
        transaction_fee_rate: float = config.TRANSACTION_FEE_RATE,
        slippage_rate: float = getattr(config, 'SLIPPAGE_RATE', 0.001),
        max_drawdown_limit: float = 0.15,  # <-- NEW: Dynamic Parameter
        max_gross_leverage: float = 2.0,   # <-- NEW: Dynamic Parameter
        live_mode: bool = False  # LIVE MARKET FLAG
    ):
        self.starting_cash = starting_cash
        self.cash = starting_cash
        self.transaction_fee_rate = transaction_fee_rate
        self.slippage_rate = slippage_rate
        self.live_mode = live_mode
        
        self.positions: Dict[str, Position] = {}
        self.equity_curve: List[float] = [starting_cash]
        self.timestamp_index: List[pd.Timestamp] = []
        self.trade_history: List[Trade] = []
        
        self.cumulative_fees = 0.0
        self.cumulative_slippage = 0.0
        
        # --- SENIOR QUANT FIX: INSTITUTIONAL RISK LIMITS ---
        self.max_gross_leverage = max_gross_leverage  
        self.max_drawdown_limit = max_drawdown_limit 
        self.killswitch_triggered = False

    def _submit_alpaca_order(self, symbol: str, quantity: int, price: float) -> Tuple[bool, str]:
        """
        STUB: Broker API abstraction. 
        In production, this translates the requested execution into a live REST API call.
        """
        side = "buy" if quantity > 0 else "sell"
        logger.info(f"LIVE API CALL -> Submit Alpaca {side} limit order for {abs(quantity)} {symbol} @ {price}")
        
        return True, "Live order successfully routed to broker."
    
    def execute_trade(self, symbol: str, quantity: int, price: float, timestamp: Optional[pd.Timestamp] = None) -> Tuple[bool, str]:
        # --- RISK CHECK 1: MAXIMUM DRAWDOWN KILLSWITCH ---
        if self.killswitch_triggered:
            return False, f"SYSTEM HALTED: Portfolio Drawdown exceeded {self.max_drawdown_limit*100}%. Capital preservation active."
            
        if quantity == 0:
            return False, "Cannot execute trade with quantity = 0"
            
        if timestamp is None:
            timestamp = pd.Timestamp.now()
            
        # =========================================================
        # BROKER API ROUTING
        # =========================================================
        if self.live_mode:
            # Route to live exchange
            success, msg = self._submit_alpaca_order(symbol, quantity, price)
            if not success:
                return False, msg

        # --- RISK CHECK 2: REGULATION T GROSS LEVERAGE LIMIT ---
        current_equity = self.calculate_total_equity({symbol: price})
        current_gross_exposure = sum([abs(p.quantity * price) for p in self.positions.values()])
        projected_exposure = current_gross_exposure + abs(quantity * price)
        
        if (projected_exposure / current_equity) > self.max_gross_leverage:
            return False, f"RISK REJECTION: Projected leverage {(projected_exposure/current_equity):.1%} exceeds Reg T limit of {self.max_gross_leverage*100}%"

        # --- THIS IS THE SECTION THAT WAS MISSING ---
        trade_value = abs(quantity) * price
        commission_fee = trade_value * self.transaction_fee_rate
        slippage_per_share = price * self.slippage_rate
        slippage_total = slippage_per_share * abs(quantity)
        total_transaction_cost = commission_fee + slippage_total
        
        if quantity > 0:
            cash_impact = trade_value + total_transaction_cost
            if self.cash < cash_impact and not self.live_mode:
                return False, f"Insufficient cash: need ${cash_impact:,.2f}, have ${self.cash:,.2f}"
            self.cash -= cash_impact
        else:
            cash_impact = trade_value - total_transaction_cost
            self.cash += cash_impact
        
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol)
        
        self.positions[symbol].add_quantity(quantity, price)
        if self.positions[symbol].is_closed():
            del self.positions[symbol]
        
        trade = Trade(symbol, quantity, price, timestamp, commission_fee, slippage_per_share)
        self.trade_history.append(trade)
        
        self.cumulative_fees += commission_fee
        self.cumulative_slippage += slippage_total
        
        side = "BUY" if quantity > 0 else "SELL"
        # Return Tuple correctly so Engine can unpack it
        return True, f"{side} {abs(quantity)} {symbol} @ ${price:.2f} executed @ ${trade.executed_price:.2f}"
    
    def calculate_total_equity(self, price_dict: Dict[str, float]) -> float:
        total_equity = self.cash
        for symbol, position in self.positions.items():
            if symbol in price_dict:
                total_equity += position.get_market_value(price_dict[symbol])
        return total_equity
    
    def update_equity_curve(self, timestamp: pd.Timestamp, price_dict: Dict[str, float]) -> None:
        current_equity = self.calculate_total_equity(price_dict)
        self.equity_curve.append(current_equity)
        self.timestamp_index.append(timestamp)
        
        # --- CONTINUOUS RISK MONITORING ---
        if not self.killswitch_triggered:
            peak_equity = max(self.equity_curve)
            current_dd = (peak_equity - current_equity) / peak_equity
            if current_dd >= self.max_drawdown_limit:
                self.killswitch_triggered = True
                logger.critical(f"🚨 KILLSWITCH TRIGGERED! Drawdown hit {current_dd:.2%}. Halting all new entries.")
    
    def get_cost_breakdown(self) -> Dict[str, float]:
        return {
            'total_fees': self.cumulative_fees,
            'total_slippage': self.cumulative_slippage,
            'total_costs': self.cumulative_fees + self.cumulative_slippage
        }