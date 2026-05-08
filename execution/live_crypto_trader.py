"""
Live Trading Execution Orchestrator (Crypto)
=================================================

1. Connects directly to PostgreSQL database via SQLAlchemy
2. Queries the 'optimization_crypto' table for winning parameters
3. Enforces Portfolio-Level Risk Limits (Gross Exposure & Drawdown)
4. WARMS UP empty strategies with historical crypto data
5. Fetches latest daily bar from Alpaca Crypto API and routes live orders
6. 24/7 Execution: Uses GTC (Good 'Til Canceled) limit orders
7. ALERTS: Telegram notifications for midnight runs and trade executions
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
from sqlalchemy import create_engine # <-- NEW IMPORT FOR DIRECT SQL QUERIES

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

# Alpaca Crypto SDK
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, CryptoLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame

# Custom Modules
import config
from core.notifier import notifier
from strategies.base import Strategy
from strategies.mean_reversion import BollingerBandsStrategy
from strategies.momentum import MomentumStrategy, RSIStrategy, MeanRevertingKalmanStrategy
from strategies.trend_following import DonchianBreakoutStrategy, MACDStrategy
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
}

class PortfolioRiskManager:
    def __init__(self, max_drawdown_pct: float = 0.15, max_gross_exposure: float = 1.0):
        # Crypto allows slightly higher drawdown tolerance (15%) due to inherent volatility
        self.max_drawdown_pct = max_drawdown_pct      
        self.max_gross_exposure = max_gross_exposure  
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
        
        # --- FETCH OPTIMAL CRYPTO STRATEGIES DIRECTLY FROM DATABASE ---
        self.active_strategies = self._load_winning_strategies(min_sharpe)

    def _warmup_strategy(self, symbol: str, strategy: Strategy):
        if not self.crypto_data_client: return
            
        logger.info(f"   -> Warming up {symbol} buffers with 100 days of historical data...")
        start_dt = pd.to_datetime('today').tz_localize('UTC') - pd.Timedelta(days=150)
        
        request_params = CryptoBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=start_dt
        )
        try:
            bars = self.crypto_data_client.get_crypto_bars(request_params)
            if not bars.data or symbol not in bars.data:
                logger.warning(f"   -> Could not fetch warmup data for {symbol}.")
                return
                
            df = bars.df.reset_index(level=0, drop=True)
            df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)
            
            for i in range(len(df) - 1):
                strategy.on_bar(df.iloc[i])
                
            logger.info(f"   -> Successfully primed {symbol} with {len(df)-1} historical bars.")
        except Exception as e:
            logger.error(f"   -> Warmup failed for {symbol}: {e}")

    def _load_winning_strategies(self, min_sharpe: float) -> List[Dict[str, Any]]:
        # =====================================================================
        # EXPLICIT SQL QUERY INJECTION - POINTING TO CRYPTO TABLE
        # =====================================================================
        db_user = getattr(config, 'DB_USER', os.getenv('DB_USER', 'admin'))
        db_pass = getattr(config, 'DB_PASS', os.getenv('DB_PASS', 'password'))
        db_host = getattr(config, 'DB_HOST', os.getenv('DB_HOST', 'quant_postgres'))
        db_port = getattr(config, 'DB_PORT', os.getenv('DB_PORT', '5432'))
        db_name = getattr(config, 'DB_NAME', os.getenv('DB_NAME', 'quant_fund'))

        engine_url = f"postgresql://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}"
        
        try:
            engine = create_engine(engine_url)
            logger.info(f"Connected to Database: {db_host}/{db_name}")
            
            # --- THIS IS YOUR EDITABLE SQL QUERY! ---
            # Targeting 'optimization_crypto' generated by make backtest-crypto
            sql_query = """
                SELECT * FROM optimization_crypto
            """
            
            df = pd.read_sql(sql_query, engine)
            logger.info(f"Successfully fetched {len(df)} rows from optimization_crypto table.")
            
        except Exception as e:
            logger.error(f"FATAL Database Query Error: {e}")
            sys.exit(1)

        if df.empty:
            logger.error("No database records found in table 'optimization_crypto'. Run make backtest-crypto first.")
            sys.exit(1)
            
        # Filter strictly by the min_sharpe threshold requested
        winners = df[df['Test_Sharpe'] >= min_sharpe]
        
        if winners.empty:
            logger.warning(f"No crypto strategies met the minimum Test_Sharpe of {min_sharpe}.")
            sys.exit(0)
            
        active_strats = []
        for _, row in winners.iterrows():
            ticker = row['Ticker']
            strat_name = row['Strategy']
            
            try:
                best_params = ast.literal_eval(row['Best_Parameters'])
            except:
                logger.warning(f"Could not parse parameters for {ticker}, skipping...")
                continue
            
            StrategyClass = STRATEGY_MAP.get(strat_name)
            if not StrategyClass: continue
                
            strategy_instance = StrategyClass(**best_params)
            state_file = f"states_crypto/{ticker}_{strat_name.replace(' ', '_')}_state.pkl"
            os.makedirs('states_crypto', exist_ok=True)
            
            if os.path.exists(state_file):
                strategy_instance.load_state(state_file)
            else:
                strategy_instance.load_state(state_file)
                self._warmup_strategy(ticker, strategy_instance)
            
            active_strats.append({
                'ticker': ticker,
                'strategy': strategy_instance,
                'state_file': state_file
            })
            logger.info(f"Loaded {ticker} using {strat_name} (Sharpe: {row['Test_Sharpe']:.2f})")
            
        return active_strats

    def fetch_latest_bar(self, symbol: str) -> Tuple[Optional[pd.Series], float]:
        if not self.crypto_data_client:
            return pd.Series({'Open': 50000.0, 'High': 51000.0, 'Low': 49000.0, 'Close': 50500.0, 'Volume': 100}), 1500.0

        start_dt = pd.to_datetime('today').tz_localize('UTC') - pd.Timedelta(days=30)
        request_params = CryptoBarsRequest(
            symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start_dt
        )
        try:
            bars = self.crypto_data_client.get_crypto_bars(request_params)
            if not bars.data or symbol not in bars.data:
                logger.warning(f"No recent data found for {symbol} on Alpaca Crypto.")
                return None, 0.0
                
            df = bars.df.reset_index(level=0, drop=True)
            df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)
            
            df['PrevClose'] = df['Close'].shift(1)
            df['TR'] = np.maximum(df['High'] - df['Low'], 
                       np.maximum(abs(df['High'] - df['PrevClose']), 
                                  abs(df['Low'] - df['PrevClose'])))
            atr = df['TR'].rolling(window=14).mean().iloc[-1]
            
            return df.iloc[-1], atr
        except Exception as e:
            logger.error(f"Failed to fetch crypto data for {symbol}: {e}")
            return None, 0.0

    def run_daily_cycle(self):
        logger.info("Starting Daily Crypto Execution Cycle...")
        
        # Note: No 'is_trading_day()' check here because Crypto markets are 24/7!
        
        if self.trade_client:
            account = self.trade_client.get_account()
            total_equity = float(account.equity)
            buying_power = float(account.buying_power)
            positions = self.trade_client.get_all_positions()
        else:
            total_equity, buying_power, positions = 100000.0, 200000.0, []
            
        logger.info(f"Account Equity: ${total_equity:,.2f} | Buying Power: ${buying_power:,.2f}")
        
        if self.trade_client:
            current_exposure = sum(abs(float(p.market_value)) for p in positions)
        else:
            current_exposure = 0.0

        if notifier:
            summary_msg = f"🪙 <b>Midnight Crypto Summary</b>\nEquity: ${total_equity:,.2f}\nExposure: {(current_exposure/total_equity):.1%}"
            notifier.send_message(summary_msg)

        if self.risk_manager.check_killswitch(total_equity):
            if self.trade_client:
                self.trade_client.close_all_positions(cancel_orders=True)
            logger.critical("ALL CRYPTO POSITIONS LIQUIDATED DUE TO DRAWDOWN.")
            sys.exit(1)

        for config in self.active_strategies:
            ticker = config['ticker']
            strategy = config['strategy']
            
            bar_data = self.fetch_latest_bar(ticker)
            if bar_data[0] is None: continue
            bar, atr = bar_data
            
            signal = strategy.on_bar(bar)
            strategy.save_state(config['state_file'])
            
            if signal == 0:
                continue
                
            price = bar['Close']
            risk_pct = 0.02 # Slightly higher base risk for crypto allocations
            
            risk_dollar = total_equity * risk_pct
            safe_atr = atr if (atr and not pd.isna(atr) and atr > 0) else (price * 0.05)
            
            # Crypto supports fractional quantities! 
            # E.g., You can buy 0.05 BTC instead of being forced to buy 1 whole BTC.
            target_qty = round((risk_dollar / safe_atr), 4)
            
            max_trade_value = total_equity * 0.25 # Max 25% portfolio in one coin
            if target_qty * price > max_trade_value:
                target_qty = round((max_trade_value / price), 4)
            
            if signal < 0: target_qty = -target_qty 
                
            current_qty = sum(float(p.qty) if p.side == 'long' else -float(p.qty) for p in positions if p.symbol == ticker)
            order_qty = round((target_qty - current_qty), 4)
            
            # Ignore dust trades (less than a fraction of a coin)
            if abs(order_qty) < 0.001: continue
                
            order_value = abs(order_qty) * price
            if not self.risk_manager.validate_order(order_value, current_exposure, total_equity):
                continue
                
            BUFFER = 0.0025 # 25 BPS buffer for higher crypto spread/slippage
            
            try:
                quote_req = CryptoLatestQuoteRequest(symbol_or_symbols=ticker)
                latest_quote = self.crypto_data_client.get_crypto_latest_quote(quote_req)[ticker]
                live_ask, live_bid = float(latest_quote.ask_price), float(latest_quote.bid_price)
                if live_ask == 0 or live_bid == 0: live_ask, live_bid = price, price
            except:
                live_ask, live_bid = price, price
            
            # --- CALCULATE BRACKET ORDERS ---
            if order_qty > 0:
                side = OrderSide.BUY
                limit_price = round(live_ask * (1 + BUFFER), 2)
                sl_price = max(round(limit_price - (safe_atr * 2), 2), 0.01) 
                tp_price = round(limit_price + (safe_atr * 4), 2)
            else:
                side = OrderSide.SELL
                limit_price = round(live_bid * (1 - BUFFER), 2)
                sl_price = round(limit_price + (safe_atr * 2), 2)
                tp_price = max(round(limit_price - (safe_atr * 4), 2), 0.01)
                
            if self.trade_client:
                try:
                    # Crypto orders use TimeInForce.GTC (Good 'Til Canceled) instead of DAY
                    req = LimitOrderRequest(
                        symbol=ticker,
                        qty=abs(order_qty),
                        side=side,
                        time_in_force=TimeInForce.GTC,
                        limit_price=limit_price,
                        take_profit=TakeProfitRequest(limit_price=tp_price),
                        stop_loss=StopLossRequest(stop_price=sl_price)
                    )
                    self.trade_client.submit_order(req)
                    
                    if notifier: notifier.alert_trade(side.name, abs(order_qty), ticker, limit_price, safe_atr)
                    current_exposure += order_value
                except Exception as e:
                    logger.error(f"Failed to submit crypto bracket order for {ticker}: {e}")

if __name__ == "__main__":
    # 1. WAKE UP ALERT
    try:
        from core.notifier import TelegramNotifier
        notifier = TelegramNotifier()
        notifier.send_message("🌙 <b>Midnight Crypto Run</b>: Initializing Crypto Trader...")
    except Exception as e:
        print(f"Notifier failed: {e}")
        notifier = None

    # 2. RUN TRADER
    trader = LiveCryptoTrader(min_sharpe=1.5)
    trader.run_daily_cycle()