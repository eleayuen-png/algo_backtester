"""
Backtesting Engine v3.1 (LIVE-READY)
====================================

CRITICAL UPDATES:
1. Stateful Bar-by-Bar Processing: Removed O(N^2) bottlenecks.
2. T+1 Execution Logic: Signals map to T+1 Open prices.
3. Volatility Sizing (ATR): Risks 1% of capital per trade.
4. State Persistence: Dumps engine state to disk for live continuity.

Author: Quantitative Development Team
Date: 2026, Version: 3.1
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import logging
from collections import deque

from strategies.base import Strategy
from core.portfolio_v3 import Portfolio
import config

logger = logging.getLogger(__name__)

class BacktestEngine:
    """
    Core backtesting engine for algorithmic trading strategies (v3.1).
    
    This engine enforces strict chronological processing to eliminate look-ahead bias.
    It steps through historical data one bar at a time, passing only the latest bar 
    to the strategy (`on_bar`), and executes queued signals at the Open of the next day.
    
    Attributes:
        strategy (Strategy): Trading strategy object
        portfolio (Portfolio): Portfolio object for tracking positions
        price_data (pd.DataFrame): Historical OHLCV data
        results (Dict): Backtest results after completion
    """
    
    def __init__(
        self,
        strategy: Strategy,
        portfolio: Portfolio,
        price_data: pd.DataFrame,
        warmup_start_date: Optional[pd.Timestamp] = None,
        persist_state: bool = False
    ):
        self._validate_inputs(strategy, portfolio, price_data)
        
        self.strategy = strategy
        self.portfolio = portfolio
        self.price_data = price_data.copy()
        self.warmup_start_date = warmup_start_date
        self.persist_state = persist_state
        
        # Calculate the index where warm-up period ends and actual OOS trading begins
        self.warmup_end_idx = None
        if warmup_start_date is not None:
            mask = self.price_data.index >= warmup_start_date
            if mask.any():
                self.warmup_end_idx = mask.argmax()
            else:
                logger.warning(
                    f"warmup_start_date {warmup_start_date} is after all data. "
                    "Warm-up period will not be applied."
                )
        
        self.results = {}
        self.equity_curve = None
        self.signals_history = []
        self.daily_pnl = []
        
        # ATR / POSITION SIZING STATE
        self.tr_history = deque(maxlen=14)
        self.prev_close = None
        self.current_atr = 0.0

        logger.info(
            f"BacktestEngine v3.1 initialized: Strategy={strategy.name}, "
            f"Initial Capital=${portfolio.starting_cash:,.2f}, "
            f"Data Points={len(price_data)}"
        )

    @staticmethod
    def _validate_inputs(
        strategy: Strategy,
        portfolio: Portfolio,
        price_data: pd.DataFrame
    ) -> None:
        if not isinstance(strategy, Strategy):
            raise ValueError("strategy must be an instance of Strategy class")
        if not isinstance(portfolio, Portfolio):
            raise ValueError("portfolio must be an instance of Portfolio class")
        if price_data is None or len(price_data) < 1:
            raise ValueError("price_data must contain at least 1 row")
        
        required_columns = {'Open', 'High', 'Low', 'Close'}
        missing_columns = required_columns - set(price_data.columns)
        if missing_columns:
            raise ValueError(f"price_data missing required columns: {missing_columns}")

    def run(self, symbol: str = "TEST") -> Dict[str, Any]:
        """
        Run the backtest with strict chronological, stateful processing.
        """
        logger.info(f"Starting backtest for {symbol} ({self.price_data.index[0].date()} to {self.price_data.index[-1].date()})...")
        
        previous_equity = self.portfolio.starting_cash
        in_warmup_period = self.warmup_end_idx is not None
        
        # Track orders generated on day T to execute on Day T+1
        pending_signal = 0

        for current_idx in range(len(self.price_data)):
            timestamp = self.price_data.index[current_idx]
            bar = self.price_data.iloc[current_idx]
            
            is_warmup_row = in_warmup_period and current_idx < self.warmup_end_idx
            
            # =================================================================
            # 1. T+1 EXECUTION PHASE (Open of Day T+1)
            # Execute the signal that was generated on the previous bar
            # =================================================================
            if pending_signal != 0 and not is_warmup_row:
                open_price = bar['Open']
                
                # Volatility-Adjusted Sizing (Risk 1% of Equity)
                if self.current_atr > 0:
                    current_equity = self.portfolio.calculate_total_equity({symbol: open_price})
                    
                    # --- SENIOR QUANT FIX: Support Fractional Quantities for Crypto! ---
                    target_qty = round((0.01 * current_equity) / self.current_atr, 4)
                    
                    # State-Aware Sizing Logic
                    current_pos = self.portfolio.positions.get(symbol)
                    current_qty = current_pos.quantity if current_pos else 0
                    
                    trade_qty = 0
                    if pending_signal > 0 and current_qty <= 0:
                        trade_qty = target_qty + abs(current_qty)
                    elif pending_signal < 0 and current_qty >= 0:
                        trade_qty = -target_qty - current_qty
                    
                    if trade_qty != 0:
                        success, msg = self.portfolio.execute_trade(
                            symbol=symbol, quantity=trade_qty, price=open_price, timestamp=timestamp
                        )
                        if not success:
                            logger.warning(f"Trade failed at Open: {msg}")
                else:
                    logger.debug("Skipping execution: ATR is 0 or not yet calculated.")
                
            # Clear pending order
            pending_signal = 0
            
            # =================================================================
            # 2. UPDATE ENGINE STATE (ATR)
            # =================================================================
            high, low, close = bar['High'], bar['Low'], bar['Close']
            if self.prev_close is not None:
                tr = max(high - low, abs(high - self.prev_close), abs(low - self.prev_close))
            else:
                tr = high - low
                
            self.tr_history.append(tr)
            if len(self.tr_history) > 0:
                self.current_atr = float(np.mean(self.tr_history))
            self.prev_close = close

            # =================================================================
            # 3. STRATEGY EVALUATION PHASE (Close of Day T)
            # =================================================================
            try:
                # O(1) stateful evaluation using the single bar
                signal = self.strategy.on_bar(bar)
            except Exception as e:
                logger.debug(f"Signal exception (often warmup related): {e}")
                signal = 0
                
            self.signals_history.append({'timestamp': timestamp, 'signal': signal, 'close': close})
            
            if signal != 0:
                # Queue order for T+1 execution
                pending_signal = signal
            
            if signal != 0 and is_warmup_row:
                logger.debug(f"[WARM-UP: TRADE BLOCKED] {timestamp.strftime('%Y-%m-%d')} signal={signal}")

            # =================================================================
            # 4. MARK-TO-MARKET AND STATE PERSISTENCE
            # =================================================================
            if not is_warmup_row:
                self.portfolio.update_equity_curve(
                    timestamp=timestamp, price_dict={symbol: close}
                )
                
                current_equity = self.portfolio.equity_curve[-1]
                self.daily_pnl.append(current_equity - previous_equity)
                previous_equity = current_equity
                
                # In live mode, dump state to disk continuously so recovery is seamless
                if self.persist_state:
                    self.strategy.save_state(f"{self.strategy.name}_state.pkl")

        # Post-loop compilation
        self.equity_curve = self._build_equity_curve()
        self._compile_results(symbol)
        
        logger.info(
            f"Backtest complete. Final Equity: ${self.results['final_equity']:,.2f} "
            f"(Return: {self.results['total_return']*100:.2f}%, "
            f"Sharpe: {self.results['sharpe_ratio']:.4f})"
        )
        
        return self.results
    
    def _build_equity_curve(self) -> pd.Series:
        """Align equity values to index correctly"""
        aligned_equity = self.portfolio.equity_curve[1:] if len(self.portfolio.equity_curve) > 1 else []
        return pd.Series(aligned_equity, index=pd.DatetimeIndex(self.portfolio.timestamp_index), name='equity')
    
    def _compile_results(self, symbol: str) -> None:
        """Compile comprehensive metrics (Sharpe, Drawdown, etc.)"""
        if self.equity_curve is None or len(self.equity_curve) == 0:
            raise ValueError("No equity curve data available.")
            
        final_equity = self.equity_curve.iloc[-1]
        total_return = (final_equity - self.portfolio.starting_cash) / self.portfolio.starting_cash
        num_trades = len(self.portfolio.trade_history)
        
        start_date, end_date = self.equity_curve.index[0], self.equity_curve.index[-1]
        years = (end_date - start_date).days / 365.25
        annualized_return = ((1 + total_return) ** (1 / years) - 1) if years > 0 else total_return
        
        daily_returns = self.equity_curve.pct_change().dropna()
        daily_volatility = daily_returns.std() if len(daily_returns) > 1 else 0
        annualized_volatility = daily_volatility * np.sqrt(252)
        
        risk_free_rate = getattr(config, 'RISK_FREE_RATE', 0.02)
        sharpe_ratio = (annualized_return - risk_free_rate) / annualized_volatility if annualized_volatility > 0 else 0
        
        running_max = self.equity_curve.cummax()
        drawdown = (self.equity_curve - running_max) / running_max
        max_drawdown = drawdown.min() if len(drawdown) > 0 else 0.0
        
        drawdown_series = drawdown[drawdown < 0]
        avg_drawdown = drawdown_series.mean() if len(drawdown_series) > 0 else 0
        cost_bd = self.portfolio.get_cost_breakdown()
        
        self.results = {
            'symbol': symbol,
            'strategy_name': self.strategy.name,
            'starting_capital': self.portfolio.starting_cash,
            'final_equity': final_equity,
            'total_return': total_return,
            'annualized_return': annualized_return,
            'years_in_backtest': years,
            'daily_volatility': daily_volatility,
            'annualized_volatility': annualized_volatility,
            'sharpe_ratio': sharpe_ratio,
            'risk_free_rate': risk_free_rate,
            'max_drawdown': max_drawdown,
            'average_drawdown': avg_drawdown,
            'total_fees': cost_bd['total_fees'],
            'total_slippage': cost_bd['total_slippage'],
            'total_costs': cost_bd['total_costs'],
            'costs_as_pct_of_capital': (cost_bd['total_costs'] / self.portfolio.starting_cash) * 100 if self.portfolio.starting_cash > 0 else 0,
            'num_trades': num_trades,
            'trades_per_year': num_trades / years if years > 0 else 0,
            'equity_curve': self.equity_curve,
            'drawdown_curve': drawdown,
            'daily_returns': daily_returns,
            'trade_history': self.portfolio.trade_history
        }

    def calculate_metrics(self) -> Dict[str, float]:
        if not self.results: return {}
        return {
            'sharpe_ratio': self.results['sharpe_ratio'],
            'annualized_return': self.results['annualized_return'],
            'max_drawdown': self.results['max_drawdown'],
            'num_trades': self.results['num_trades'],
            'total_fees': self.results['total_fees'],
            'total_slippage': self.results['total_slippage'],
            'total_costs': self.results['total_costs'],
            'annualized_volatility': self.results['annualized_volatility']
        }

    def get_results(self) -> Dict[str, Any]:
        if not self.results:
            raise ValueError("Backtest has not been run yet. Call run() first.")
        return self.results.copy()
    
    def get_equity_curve(self) -> pd.Series:
        if self.equity_curve is None:
            raise ValueError("Backtest has not been run yet.")
        return self.equity_curve.copy()
    
    def print_summary(self) -> None:
        if not self.results:
            print("Backtest has not been run yet.")
            return
        
        print("\n" + "=" * 70)
        print(f"BACKTEST SUMMARY: {self.results['strategy_name']} ({self.results['symbol']})")
        print("=" * 70)
        print(f"Starting Capital:      ${self.results['starting_capital']:>34,.2f}")
        print(f"Final Equity:          ${self.results['final_equity']:>34,.2f}")
        print(f"Total Return:          {self.results['total_return']*100:>34.2f}%")
        print(f"Annualized Return:     {self.results['annualized_return']*100:>34.2f}%")
        print(f"Annualized Volatility: {self.results['annualized_volatility']*100:>34.2f}%")
        print(f"\nSharpe Ratio:          {self.results['sharpe_ratio']:>34.4f}")
        print(f"Max Drawdown:          {self.results['max_drawdown']*100:>34.2f}%")
        print(f"\nNumber of Trades:      {self.results['num_trades']:>34.0f}")
        print(f"Trades per Year:       {self.results['trades_per_year']:>34.1f}")
        print(f"\nTotal Costs:           ${self.results['total_costs']:>34,.2f}")
        print("=" * 70 + "\n")