"""
Live Trading Execution Orchestrator (Crypto) - VERBOSE LOGGING EDITION
=================================================
"""

import pandas as pd
import numpy as np
import ast
import logging
import os
import sys
from datetime import datetime
import time
from typing import Dict, Any, List, Optional, Tuple
from sqlalchemy import create_engine 

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, CryptoLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame

import config
from core.notifier import notifier
from strategies.base import Strategy
from strategies.mean_reversion import BollingerBandsStrategy
from strategies.momentum import MomentumStrategy, RSIStrategy, MeanRevertingKalmanStrategy
# --- ADDED KAMATrendStrategy TO THE IMPORTS ---
from strategies.trend_following import DonchianBreakoutStrategy, MACDStrategy, KAMATrendStrategy
from strategies.ensemble_meta import RandomForestMetaStrategy
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

STRATEGY_MAP = {
    'Bollinger Bands': BollingerBandsStrategy,
    'Momentum': MomentumStrategy,
    'RSI': RSIStrategy,
    'Kalman Mean Reversion': MeanRevertingKalmanStrategy,
    'Donchian Breakout': DonchianBreakoutStrategy,
    'MACD': MACDStrategy,
    'Random Forest Meta': RandomForestMetaStrategy,
    # --- ADDED KAMA TREND TO THE DICTIONARY ---
    'KAMA Trend': KAMATrendStrategy,
}

class PortfolioRiskManager:
    def __init__(self, max_drawdown_pct: float = 0.15, max_gross_exposure: float = 1.0, max_position_loss_pct: float = 0.10):
        self.max_drawdown_pct = max_drawdown_pct      
        self.max_gross_exposure = max_gross_exposure  
        self.max_position_loss_pct = max_position_loss_pct  # <-- NEW: Hard stop-loss per individual position (10%)
        self.peak_equity = 0.0

    def check_killswitch(self, current_equity: float) -> bool:
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity
        
        drawdown = (self.peak_equity - current_equity) / self.peak_equity if self.peak_equity > 0 else 0
        if drawdown > self.max_drawdown_pct:
            logger.critical(f"CRYPTO RISK KILLSWITCH TRIGGERED: Drawdown {drawdown:.2%} > {self.max_drawdown_pct:.2%}")
            if notifier: notifier.alert_killswitch(drawdown)
            return True
        return False

    def validate_order(self, order_value: float, current_exposure: float, total_equity: float) -> bool:
        projected_exposure = (current_exposure + abs(order_value)) / total_equity
        if projected_exposure > self.max_gross_exposure:
            logger.warning(f"RISK REJECTION: Projected exposure {projected_exposure:.2%} exceeds limit of {self.max_gross_exposure:.2%}")
            return False
        return True

    def enforce_position_stops(self, positions, trade_client) -> List[str]:
        """NEW: Checks all active positions and liquidates any that breach the hard stop-loss."""
        liquidated_symbols = []
        for p in positions:
            pl_pct = float(p.unrealized_plpc)
            if pl_pct < -self.max_position_loss_pct:
                logger.warning(f"🚨 POSITION STOP-LOSS: {p.symbol} is down {pl_pct:.2%}. Liquidating!")
                if trade_client:
                    try:
                        trade_client.close_position(p.symbol)
                        liquidated_symbols.append(p.symbol)
                        if notifier: 
                            notifier.send_message(f"🚨 <b>STOP LOSS TRIGGERED</b>\nLiquidated <b>{p.symbol}</b> at {pl_pct:.2%} loss to protect capital.")
                    except Exception as e:
                        logger.error(f"Failed to stop-loss {p.symbol}: {e}")
        return liquidated_symbols

class LiveCryptoTrader:
    def __init__(self, min_sharpe: float = 1.5):
        api_key = getattr(config, 'ALPACA_API_KEY', 'YOUR_KEY')
        secret_key = getattr(config, 'ALPACA_SECRET_KEY', 'YOUR_SECRET')
        
        if api_key == 'YOUR_KEY':
            logger.warning("ALPACA_API_KEY not set in config.py! Running in dry-run mode.")
            self.trade_client = None
            self.crypto_data_client = None
        else:
            self.trade_client = TradingClient(api_key, secret_key, paper=True)
            self.crypto_data_client = CryptoHistoricalDataClient(api_key, secret_key)
            
        self.risk_manager = PortfolioRiskManager(max_drawdown_pct=0.15, max_gross_exposure=1.0)
        self.active_strategies = self._load_winning_strategies(min_sharpe)

    def _warmup_strategy(self, symbol: str, strategy: Strategy):
        if not self.crypto_data_client: return
        start_dt = pd.to_datetime('today').tz_localize('UTC') - pd.Timedelta(days=150)
        request_params = CryptoBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start_dt)
        try:
            bars = self.crypto_data_client.get_crypto_bars(request_params)
            if not bars.data or symbol not in bars.data: return
            df = bars.df.reset_index(level=0, drop=True)
            df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)
            for i in range(len(df) - 1):
                strategy.on_bar(df.iloc[i])
        except Exception as e:
            logger.error(f"Warmup failed for {symbol}: {e}")

    def _load_winning_strategies(self, min_sharpe: float) -> List[Dict[str, Any]]:
        db_user = getattr(config, 'DB_USER', os.getenv('DB_USER', 'admin'))
        db_pass = getattr(config, 'DB_PASS', os.getenv('DB_PASS', 'password'))
        db_host = getattr(config, 'DB_HOST', os.getenv('DB_HOST', 'quant_postgres'))
        db_port = getattr(config, 'DB_PORT', os.getenv('DB_PORT', '5432'))
        db_name = getattr(config, 'DB_NAME', os.getenv('DB_NAME', 'quant_fund'))

        engine_url = f"postgresql://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}"
        
        try:
            engine = create_engine(engine_url)
            sql_query = "SELECT * FROM optimization_crypto"
            df = pd.read_sql(sql_query, engine)
        except Exception as e:
            logger.error(f"FATAL Database Query Error: {e}")
            sys.exit(1)

        if df.empty:
            logger.error("No database records found in table 'optimization_crypto'.")
            sys.exit(1)
            
        winners = df[df['Test_Sharpe'] >= min_sharpe]
        
        logger.info(f"Database Scan Complete: Found {len(df)} total strategies.")
        logger.info(f"Filter Check: {len(winners)} strategies passed the Sharpe >= {min_sharpe} threshold.")
        
        if winners.empty:
            logger.warning("ABORTING: No strategies met the Sharpe requirement. Consider lowering min_sharpe.")
            sys.exit(0)
            
        active_strats = []
        for _, row in winners.iterrows():
            ticker = row['Ticker']
            strat_name = row['Strategy']
            
            try:
                best_params = ast.literal_eval(row['Best_Parameters'])
            except Exception as e:
                # UN-SILENCED LOG: This will tell us if it's failing to parse the parameters
                logger.warning(f"⚠️ Skipped {ticker} ({strat_name}): Could not parse parameters - {e}")
                continue
            
            StrategyClass = STRATEGY_MAP.get(strat_name)
            if not StrategyClass:
                # UN-SILENCED LOG: This will tell us if the strategy names in DB don't match the dictionary
                logger.warning(f"⚠️ Skipped {ticker}: Strategy '{strat_name}' is not in the STRATEGY_MAP dictionary.")
                continue
                
            # === INSTANTIATE THE STRATEGY (This is the missing line I added back!) ===
            strategy_instance = StrategyClass(**best_params)
                
            # === THE FIX: Replace slashes so the OS doesn't think it's a folder ===
            safe_ticker = ticker.replace('/', '_').replace('-', '_')
            state_file = f"states_crypto/{safe_ticker}_{strat_name.replace(' ', '_')}_state.pkl"
            os.makedirs('states_crypto', exist_ok=True)
            
            if os.path.exists(state_file):
                strategy_instance.load_state(state_file)
            else:
                strategy_instance.load_state(state_file)
                self._warmup_strategy(ticker, strategy_instance)
            
            active_strats.append({'ticker': ticker, 'strategy': strategy_instance, 'state_file': state_file})
            logger.info(f"Loaded {ticker} using {strat_name} (Sharpe: {row['Test_Sharpe']:.2f})")
            
        return active_strats

    def fetch_latest_bar(self, symbol: str) -> Tuple[Optional[pd.Series], float]:
        if not self.crypto_data_client:
            return pd.Series({'Open': 50000.0, 'High': 51000.0, 'Low': 49000.0, 'Close': 50500.0, 'Volume': 100}), 1500.0

        start_dt = pd.to_datetime('today').tz_localize('UTC') - pd.Timedelta(days=30)
        request_params = CryptoBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start_dt)
        try:
            bars = self.crypto_data_client.get_crypto_bars(request_params)
            if not bars.data or symbol not in bars.data: return None, 0.0
            df = bars.df.reset_index(level=0, drop=True)
            df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)
            df['PrevClose'] = df['Close'].shift(1)
            df['TR'] = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['PrevClose']), abs(df['Low'] - df['PrevClose'])))
            atr = df['TR'].rolling(window=14).mean().iloc[-1]
            return df.iloc[-1], atr
        except Exception as e:
            logger.error(f"Failed to fetch crypto data for {symbol}: {e}")
            return None, 0.0

    def run_daily_cycle(self):
        logger.info("Starting Daily Crypto Execution Cycle...")
        
        if self.trade_client:
            account = self.trade_client.get_account()
            total_equity = float(account.equity)
            positions = self.trade_client.get_all_positions()
        else:
            total_equity, positions = 100000.0, []
            
        # --- NEW: Check individual position stop-losses before calculating total exposure ---
        liquidated_symbols = self.risk_manager.enforce_position_stops(positions, self.trade_client)
        if self.trade_client and liquidated_symbols:
            # Refresh positions if we just closed some, so exposure calculations are accurate
            positions = self.trade_client.get_all_positions()

        current_exposure = sum(abs(float(p.market_value)) for p in positions) if self.trade_client else 0.0

        if notifier:
            summary_msg = f"🪙 <b>Midnight Crypto Summary</b>\nEquity: ${total_equity:,.2f}\nExposure: {(current_exposure/total_equity):.1%}"
            notifier.send_message(summary_msg)

        if self.risk_manager.check_killswitch(total_equity): sys.exit(1)

        for config in self.active_strategies:
            ticker = config['ticker']
            strategy = config['strategy']
            logger.info(f"--- Processing {ticker} ---")
            
            # --- NEW: Skip trading this coin today if it just hit the stop-loss ---
            if ticker in liquidated_symbols:
                logger.warning(f"[{ticker}] Skipping today because it was just liquidated by the Stop-Loss guard.")
                continue
            
            bar_data = self.fetch_latest_bar(ticker)
            if bar_data[0] is None: 
                logger.warning(f"[{ticker}] No price bar fetched. Skipping.")
                continue
                
            bar, atr = bar_data
            signal = strategy.on_bar(bar)
            strategy.save_state(config['state_file'])
            
            logger.info(f"[{ticker}] Model Signal: {signal} (1=Buy, -1=Sell, 0=Hold)")
            if signal == 0:
                continue
                
            price = bar['Close']
            risk_pct = 0.02 
            risk_dollar = total_equity * risk_pct
            safe_atr = atr if (atr and not pd.isna(atr) and atr > 0) else (price * 0.05)
            
            target_qty = round((risk_dollar / safe_atr), 4)
            
            # --- FIX: Re-added the Max Exposure Cap (15%) to prevent ballooning positions! ---
            max_trade_value = total_equity * 0.15 
            if target_qty * price > max_trade_value:
                target_qty = round((max_trade_value / price), 4)
                logger.info(f"[{ticker}] Target size capped at 15% maximum exposure limit.")

            if signal < 0: target_qty = -target_qty 
                
            current_qty = sum(float(p.qty) if p.side == 'long' else -float(p.qty) for p in positions if p.symbol == ticker)
            order_qty = round((target_qty - current_qty), 4)
            
            logger.info(f"[{ticker}] Target Qty: {target_qty} | Current Qty: {current_qty} | Needed Order Qty: {order_qty}")
            
            if abs(order_qty) < 0.001: 
                logger.info(f"[{ticker}] Order quantity too small or already at target. Skipping.")
                continue
                
            order_value = abs(order_qty) * price
            if not self.risk_manager.validate_order(order_value, current_exposure, total_equity):
                continue
                
            try:
                if order_qty > 0:
                    side, limit_price = OrderSide.BUY, round(price * 1.0025, 2)
                    sl_price, tp_price = max(round(limit_price - (safe_atr * 2), 2), 0.01), round(limit_price + (safe_atr * 4), 2)
                else:
                    side, limit_price = OrderSide.SELL, round(price * 0.9975, 2)
                    sl_price, tp_price = round(limit_price + (safe_atr * 2), 2), max(round(limit_price - (safe_atr * 4), 2), 0.01)
                    
                req = LimitOrderRequest(
                    symbol=ticker, qty=abs(order_qty), side=side, time_in_force=TimeInForce.GTC,
                    limit_price=limit_price, take_profit=TakeProfitRequest(limit_price=tp_price), stop_loss=StopLossRequest(stop_price=sl_price)
                )
                if self.trade_client:
                    self.trade_client.submit_order(req)
                    logger.info(f"[{ticker}] SUCCESS: Submitted {side.name} order for {abs(order_qty)} @ {limit_price}")
                    if notifier: notifier.alert_trade(side.name, abs(order_qty), ticker, limit_price, safe_atr)
                    current_exposure += order_value
            except Exception as e:
                logger.error(f"[{ticker}] Failed to submit bracket order: {e}")

if __name__ == "__main__":
    try:
        from core.notifier import TelegramNotifier
        notifier = TelegramNotifier()
        notifier.send_message("🌙 <b>Midnight Crypto Run</b>: Initializing Crypto Trader...")
    except:
        notifier = None

    trader = LiveCryptoTrader(min_sharpe=1.5)
    trader.run_daily_cycle()