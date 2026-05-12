"""
Live Trading Execution Orchestrator (US Equities)
=================================================

1. Auto-detects the newest Master_Optimization_Summary.csv
2. Filters for Test_Sharpe > 1.5
3. Instantiates strategies with Best_Parameters
4. Enforces Portfolio-Level Risk Limits (Gross Exposure & Drawdown)
5. WARMS UP empty strategies with 100 days of historical data (Cold Start Fix)
6. Fetches latest bar from Alpaca and routes live orders
7. EXECUTION UPGRADE: Uses 15 BPS Slippage-Protected Limit Orders.
8. RISK UPGRADE: Volatility-Adjusted Sizing (ATR) - Risks 1% per trade.
9. ALERTS: Telegram notifications for summaries, trades, and risk events.
10. STRATEGIES: Supports Mean-Reversion and Trend-Following.
"""

import pandas as pd
import numpy as np
import ast
import logging
import os
import sys
import glob
from datetime import datetime
import time  # <-- NEW IMPORT FOR LATENCY TRACKING
from typing import Dict, Any, List, Optional, Tuple
from sqlalchemy import create_engine # <-- NEW IMPORT FOR DIRECT SQL QUERIES

# --- SENIOR QUANT FIX: Universal Module Path Resolution ---
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Alpaca News API imports
from alpaca.data.historical import NewsClient
from alpaca.data.requests import NewsRequest

# Hugging Face Transformers for sentiment analysis
from transformers import pipeline

# Alpaca SDK
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, GetCalendarRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# ✅ CLEAN ABSOLUTE IMPORTS (No sys.path.append hacks!)
import config
from core.notifier import notifier
from core.paths import TICKERS_EQUITIES
from strategies.base import Strategy
from strategies.mean_reversion import BollingerBandsStrategy
from strategies.momentum import MomentumStrategy, RSIStrategy, MeanRevertingKalmanStrategy
from strategies.trend_following import DonchianBreakoutStrategy, MACDStrategy
from strategies.ensemble_meta import RandomForestMetaStrategy
import pickle
from collections import Counter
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
    def __init__(self, max_drawdown_pct: float = 0.10, max_gross_exposure: float = 1.0, max_position_loss_pct: float = 0.10):
        self.max_drawdown_pct = max_drawdown_pct      
        self.max_gross_exposure = max_gross_exposure  
        self.max_position_loss_pct = max_position_loss_pct  # <-- NEW: Hard stop-loss per individual position (10%)
        self.peak_equity = 0.0

    def check_killswitch(self, current_equity: float) -> bool:
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity
        
        drawdown = (self.peak_equity - current_equity) / self.peak_equity if self.peak_equity > 0 else 0
        if drawdown > self.max_drawdown_pct:
            logger.critical(f"RISK KILLSWITCH TRIGGERED: Drawdown {drawdown:.2%} > {self.max_drawdown_pct:.2%}")
            notifier.alert_killswitch(drawdown)  # <-- TELEGRAM CRITICAL ALERT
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



class LiveTrader:
    def __init__(self, min_sharpe: float = 1.5):
        api_key = getattr(config, 'ALPACA_API_KEY', 'YOUR_KEY')
        secret_key = getattr(config, 'ALPACA_SECRET_KEY', 'YOUR_SECRET')
        
        if api_key == 'YOUR_KEY':
            logger.warning("ALPACA_API_KEY not set in config.py! Running in dry-run/simulation mode.")
            self.trade_client = None
            self.data_client = None
            self.news_client = None
        else:
            self.trade_client = TradingClient(api_key, secret_key, paper=True)
            self.data_client = StockHistoricalDataClient(api_key, secret_key)
            self.news_client = NewsClient(api_key, secret_key)
            
        # --- FINBERT INITIALIZATION ---
        logger.info("Loading FinBERT NLP Sentiment Model...")
        self.sentiment_analyzer = pipeline("sentiment-analysis", model="ProsusAI/finbert")
        
        self.risk_manager = PortfolioRiskManager(max_drawdown_pct=0.10, max_gross_exposure=1.0)
        
        # --- FETCH OPTIMAL STRATEGIES DIRECTLY FROM DATABASE ---
        self.active_strategies = self._load_winning_strategies(min_sharpe)

        # --- HMM REGIME MODEL ---
        self.hmm_model = None
        self.calm_state = None
        self._load_hmm_model()

    def _load_hmm_model(self):
        try:
            model_path = os.path.join(os.path.dirname(__file__), 'hmm_model.pkl')
            with open(model_path, 'rb') as f:
                hmm_data = pickle.load(f)
                self.hmm_model = hmm_data['model']
                self.calm_state = hmm_data['calm_state']
            logger.info("Equities 3-State HMM Market Regime Brain loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load HMM model ({e}). Operating in All-Weather mode.")

    def get_market_regime(self):
        if not self.hmm_model or not self.data_client: return "UNKNOWN"
        try:
            # SHOCK ABSORBER: Fetch 15 days of SPY to guarantee 5 valid voting days
            start_dt = pd.to_datetime('today').tz_localize('UTC') - pd.Timedelta(days=15)
            request_params = StockBarsRequest(
                symbol_or_symbols="SPY", 
                timeframe=TimeFrame.Day, 
                start=start_dt,
                feed=DataFeed.IEX
            )
            
            bars = self.data_client.get_stock_bars(request_params)
            if not bars.data or "SPY" not in bars.data:
                logger.warning("Could not fetch SPY data from Alpaca for HMM regime detection.")
                return "UNKNOWN"
                
            spy = bars.df.reset_index(level=0, drop=True)
            spy.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)
            
            spy['Log_Return'] = np.log(spy['Close'] / spy['Close'].shift(1))
            spy['Range'] = (spy['High'] - spy['Low']) / spy['Close']
            spy.dropna(inplace=True)
            
            # Grab the last 5 days of data
            latest_features = spy[['Log_Return', 'Range']].tail(5).values
            
            # AI predicts the state for each of the last 5 days
            recent_states = self.hmm_model.predict(latest_features)
            
            # The "Vote": What was the most common state over the last 5 days?
            dominant_state = Counter(recent_states).most_common(1)[0][0]
            
            if dominant_state == self.calm_state:
                return "LOW_VOLATILITY"
            else:
                return "HIGH_VOLATILITY"
        except Exception as e:
            logger.error(f"Failed to detect market regime: {e}")
            return "UNKNOWN"

    def get_news_sentiment(self, symbol: str) -> float:
        if not self.news_client: return 0.0
        try:
            # --- SENIOR QUANT FIX 2: START LATENCY STOPWATCH ---
            start_time = time.time()
            
            req = NewsRequest(symbols=[symbol], limit=5)
            news_response = self.news_client.get_news(req)
            if not news_response.news:
                return 0.0
                
            # --- SENIOR QUANT FIX 1: BATCH INFERENCE (NO FOR-LOOPS) ---
            # Extract all headlines into a single list
            headlines = [article.headline for article in news_response.news]
            
            # Feed the entire list into FinBERT at once (Parallel Vectorization)
            results = self.sentiment_analyzer(headlines)
            
            score = 0.0
            for result in results:
                if result['label'] == 'positive':
                    score += result['score']
                elif result['label'] == 'negative':
                    score -= result['score']
                
            avg_score = score / len(headlines)
            
            # --- LATENCY FAIL-OPEN CHECK ---
            elapsed_time = time.time() - start_time
            if elapsed_time > 1.5:
                logger.warning(f"⚠️ LATENCY ALERT: NLP for {symbol} took {elapsed_time:.2f}s. Slippage risk increased!")
                
            return avg_score
            
        except Exception as e:
            logger.warning(f"Failed to fetch news sentiment for {symbol}: {e}")
            return 0.0

    def is_trading_day(self) -> bool:
        if not self.trade_client:
            return True  
            
        today = pd.Timestamp('today', tz='America/New_York').date()
        
        try:
            req = GetCalendarRequest(start=today, end=today)
            calendar = self.trade_client.get_calendar(req)
            return len(calendar) > 0
        except Exception as e:
            logger.error(f"Failed to fetch market calendar from Alpaca: {e}")
            return True 

    def _warmup_strategy(self, symbol: str, strategy: Strategy):
        if not self.data_client: return
            
        logger.info(f"   -> Warming up {symbol} buffers with 100 days of historical data...")
        start_dt = pd.to_datetime('today').tz_localize('UTC') - pd.Timedelta(days=150)
        
        request_params = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=start_dt,
            feed=DataFeed.IEX
        )
        try:
            bars = self.data_client.get_stock_bars(request_params)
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
        # EXPLICIT SQL QUERY INJECTION (REPLACES CSV/HIDDEN LOADERS)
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
            # You can now add things like "AND Win_Rate > 0.5" or "AND Total_Trades > 20" directly here!
            sql_query = """
                SELECT * FROM optimization_equities
            """
            
            df = pd.read_sql(sql_query, engine)
            logger.info(f"Successfully fetched {len(df)} rows from optimization_equities table.")
            
        except Exception as e:
            logger.error(f"FATAL Database Query Error: {e}")
            sys.exit(1)

        if df.empty:
            logger.error("No database records found in table 'optimization_equities'. Run make backtest-equities first.")
            sys.exit(1)
            
        # Filter strictly by the min_sharpe threshold requested
        winners = df[df['Test_Sharpe'] >= min_sharpe]
        
        if winners.empty:
            logger.warning(f"No strategies met the minimum Test_Sharpe of {min_sharpe}.")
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
            state_file = f"states/{ticker}_{strat_name.replace(' ', '_')}_state.pkl"
            os.makedirs('states', exist_ok=True)
            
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
        if not self.data_client:
            return pd.Series({'Open': 150.0, 'High': 152.0, 'Low': 149.0, 'Close': 151.0, 'Volume': 10000}), 5.0

        start_dt = pd.to_datetime('today').tz_localize('UTC') - pd.Timedelta(days=30)
        request_params = StockBarsRequest(
            symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start_dt, feed=DataFeed.IEX  
        )
        try:
            bars = self.data_client.get_stock_bars(request_params)
            if not bars.data or symbol not in bars.data:
                logger.warning(f"No recent data found for {symbol} on Alpaca.")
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
            logger.error(f"Failed to fetch data for {symbol}: {e}")
            return None, 0.0

    def run_daily_cycle(self):
        logger.info("Starting Daily Execution Cycle...")
        
        if not self.is_trading_day():
            logger.info("MARKET CLOSED: Today is a weekend or public holiday.")
            logger.info("Halting execution to prevent state corruption.")
            sys.exit(0)
        
        if self.trade_client:
            account = self.trade_client.get_account()
            total_equity = float(account.equity)
            buying_power = float(account.buying_power)
            positions = self.trade_client.get_all_positions()
        else:
            total_equity, buying_power, positions = 100000.0, 200000.0, []
            
        logger.info(f"Account Equity: ${total_equity:,.2f} | Buying Power: ${buying_power:,.2f}")
        
        # --- NEW: Check individual position stop-losses before calculating total exposure ---
        liquidated_symbols = self.risk_manager.enforce_position_stops(positions, self.trade_client)
        if self.trade_client and liquidated_symbols:
            # Refresh positions if we just closed some, so exposure calculations are accurate
            positions = self.trade_client.get_all_positions()

        if self.trade_client:
            current_exposure = sum(abs(float(p.market_value)) for p in positions)
        else:
            current_exposure = 0.0

        summary_msg = f"📊 <b>Daily Equities Summary</b>\nEquity: ${total_equity:,.2f}\nExposure: {(current_exposure/total_equity):.1%}"
        notifier.send_message(summary_msg)

        # --- SENIOR QUANT FIX: FED GUARD MACRO OVERLAY ---
        macro_state_file = "macro_state.json"
        if os.path.exists(macro_state_file):
            try:
                with open(macro_state_file, 'r') as f:
                    macro_state = json.load(f)
                if macro_state.get('inverted_yield_curve', False):
                    # Hard-cap the max gross exposure to 50%
                    self.risk_manager.max_gross_exposure = 0.5
                    logger.warning(f"🏛️ FED GUARD ACTIVE: Yield Curve Inverted ({macro_state.get('t10y2y_value'):.2f}%). Capping gross exposure to 50%.")
            except Exception as e:
                logger.debug(f"Failed to read Fed Guard macro state: {e}")

        current_regime = self.get_market_regime()
        logger.info(f"HMM AI Detected Market Regime: {current_regime}")
        if current_regime != "UNKNOWN":
            notifier.send_message(f"🧠 <b>AI Regime Sensor:</b> {current_regime}")

        if self.risk_manager.check_killswitch(total_equity):
            if self.trade_client:
                self.trade_client.close_all_positions(cancel_orders=True)
            logger.critical("ALL POSITIONS LIQUIDATED DUE TO DRAWDOWN.")
            sys.exit(1)

        for config in self.active_strategies:
            ticker = config['ticker']
            strategy = config['strategy']
            
            # --- NEW: Skip trading this stock today if it just hit the stop-loss ---
            if ticker in liquidated_symbols:
                logger.warning(f"[{ticker}] Skipping today because it was just liquidated by the Stop-Loss guard.")
                continue

            mean_reversion_strats = ['Bollinger Bands', 'RSI', 'Kalman Mean Reversion']
            if current_regime == "HIGH_VOLATILITY" and strategy.name in mean_reversion_strats:
                continue
            
            bar_data = self.fetch_latest_bar(ticker)
            if bar_data[0] is None: continue
            bar, atr = bar_data
            
            signal = strategy.on_bar(bar)
            strategy.save_state(config['state_file'])
            
            if signal == 0:
                continue
                
            price = bar['Close']
            
            try:
                hrp_df = pd.read_csv('hrp_weights.csv', index_col=0)
                risk_pct = 0.05 * float(hrp_df.loc[ticker, 'weights']) if ticker in hrp_df.index else 0.01
            except:
                risk_pct = 0.01

            risk_dollar = total_equity * risk_pct
            safe_atr = atr if (atr and not pd.isna(atr) and atr > 0) else (price * 0.05)
            target_qty = int(risk_dollar / safe_atr)
            
            max_trade_value = total_equity * 0.20
            if target_qty * price > max_trade_value:
                target_qty = int(max_trade_value / price)
            
            if signal < 0: target_qty = -target_qty 
                
            current_qty = sum(int(p.qty) if p.side == 'long' else -int(p.qty) for p in positions if p.symbol == ticker)
            order_qty = target_qty - current_qty
            
            if order_qty == 0: continue
                
            order_value = abs(order_qty) * price
            if not self.risk_manager.validate_order(order_value, current_exposure, total_equity):
                continue
                
            BUFFER = 0.0015 
            
            try:
                quote_req = StockLatestQuoteRequest(symbol_or_symbols=ticker)
                latest_quote = self.data_client.get_stock_latest_quote(quote_req)[ticker]
                live_ask, live_bid = float(latest_quote.ask_price), float(latest_quote.bid_price)
                if live_ask == 0 or live_bid == 0: live_ask, live_bid = price, price
            except:
                live_ask, live_bid = price, price
            
            # --- SENIOR QUANT FIX: CALCULATE BRACKET ORDERS (3-SIGMA PROTECTION) ---
            if order_qty > 0:
                side = OrderSide.BUY
                limit_price = round(live_ask * (1 + BUFFER), 2)
                # Hard Stop-Loss 2x ATR below execution
                sl_price = max(round(limit_price - (safe_atr * 2), 2), 0.01) 
                # Take-Profit 4x ATR above execution (2:1 Reward to Risk)
                tp_price = round(limit_price + (safe_atr * 4), 2)
            else:
                side = OrderSide.SELL
                limit_price = round(live_bid * (1 - BUFFER), 2)
                # Hard Stop-Loss 2x ATR above execution
                sl_price = round(limit_price + (safe_atr * 2), 2)
                # Take-Profit 4x ATR below execution
                tp_price = max(round(limit_price - (safe_atr * 4), 2), 0.01)
                
            sentiment_score = self.get_news_sentiment(ticker)
            if side == OrderSide.BUY and sentiment_score < -0.25:
                notifier.send_message(f"🛑 <b>NLP Veto</b>: Blocked {ticker} BUY due to bad news.")
                continue
            
            if self.trade_client:
                try:
                    # --- SENIOR QUANT FIX: ATTACH BRACKET TO LIMIT ORDER ---
                    req = LimitOrderRequest(
                        symbol=ticker,
                        qty=abs(order_qty),
                        side=side,
                        time_in_force=TimeInForce.DAY,
                        limit_price=limit_price,
                        take_profit=TakeProfitRequest(limit_price=tp_price),
                        stop_loss=StopLossRequest(stop_price=sl_price)
                    )
                    self.trade_client.submit_order(req)
                    
                    notifier.alert_trade(side.name, abs(order_qty), ticker, limit_price, safe_atr)
                    current_exposure += order_value
                except Exception as e:
                    logger.error(f"Failed to submit bracket order for {ticker}: {e}")

if __name__ == "__main__":
    
    # 1. WAKE UP ALERT
    try:
        from core.notifier import TelegramNotifier
        notifier = TelegramNotifier()
        notifier.send_message("🌅 <b>US Market Wake Up</b>: Initializing Equities Trader...")
    except Exception as e:
        print(f"Notifier failed: {e}")
        notifier = None

    # 2. MARKET HOLIDAY GUARD
    from alpaca.trading.client import TradingClient
    import os
    import sys
    
    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    client = TradingClient(api_key, secret_key)
    
    clock = client.get_clock()
    if not clock.is_open:
        msg = "🛑 <b>Market Closed</b>: Today is a weekend or holiday. Going back to sleep."
        if notifier: notifier.send_message(msg)
        print(msg)
        sys.exit(0) # Exits cleanly without crashing
    trader = LiveTrader(min_sharpe=1.5)
    trader.run_daily_cycle()