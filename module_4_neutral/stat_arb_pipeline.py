import os
import sys
import json

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

import pandas as pd
import numpy as np
from itertools import combinations
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
from datetime import datetime, timedelta
import time

import config  # Pull keys securely like your live trader

# --- NOTIFIER INITIALIZATION ---
def get_notifier_instance():
    try:
        from core.notifier import TelegramNotifier
        return TelegramNotifier()
    except Exception as e:
        print(f"⚠️ Telegram Notifier not available: {e}")
        return None

notifier = get_notifier_instance()

def send_alert(message):
    if notifier:
        notifier.send_message(message)
    else:
        print(f"\n[CONSOLE]: {message}")

# --- EXECUTION MANAGER ---
class StatArbExecutor:
    def __init__(self, api_key, secret_key, paper=True):
        self.trading_client = TradingClient(api_key, secret_key, paper=paper)
        self.allocation_per_pair = 2000  # Total $2000 per pair ($1k long, $1k short)

    def execute_pair_trade(self, pair_str, signal, price_a, price_b):
        """
        Parses signal like 'Short MU, Long LRCX' and places orders using WHOLE SHARES.
        """
        try:
            assets = pair_str.split(" - ")
            
            side_a = OrderSide.BUY if "Long " + assets[0] in signal else OrderSide.SELL
            side_b = OrderSide.BUY if "Long " + assets[1] in signal else OrderSide.SELL
            
            # --- FIX: Calculate WHOLE SHARES (qty) to bypass Alpaca's ban on fractional shorting ---
            qty_a = max(1, int((self.allocation_per_pair / 2) / price_a))
            qty_b = max(1, int((self.allocation_per_pair / 2) / price_b))
            
            print(f"🚀 Executing Trade: {assets[0]} ({side_a}, {qty_a} shares) & {assets[1]} ({side_b}, {qty_b} shares)")
            
            for asset, side, qty in zip(assets, [side_a, side_b], [qty_a, qty_b]):
                order_data = MarketOrderRequest(
                    symbol=asset,
                    qty=qty,  # Using whole shares instead of notional ($)
                    side=side,
                    time_in_force=TimeInForce.DAY  
                )
                self.trading_client.submit_order(order_data)
                
            return True, "✅ Ordered"
            
        except Exception as e:
            # Extract exact API error so Telegram tells us exactly what went wrong
            error_text = str(e)
            if "message" in error_text:
                try:
                    err_dict = json.loads(error_text.replace("'", '"'))
                    error_text = err_dict.get("message", error_text)
                except:
                    pass
            print(f"🚨 Execution Error for {pair_str}: {error_text}")
            return False, f"❌ Failed: {error_text[:50]}" 

# --- SCANNER PIPELINE ---
class StatArbPipeline:
    def __init__(self, tickers=None):
        if tickers is None:
            tickers_file = os.path.join(ROOT_DIR, 'data', 'tickers.txt')
            if os.path.exists(tickers_file):
                with open(tickers_file, 'r') as f:
                    raw_lines = [line.strip() for line in f if line.strip()]
                    self.tickers = [t for t in raw_lines if not t.startswith('#')][:30] 
            else:
                self.tickers = ['AAPL', 'MSFT', 'GOOGL', 'META', 'AMZN', 'NVDA', 'AMD', 'INTC', 'TSM', 'ASML']
        else:
            self.tickers = tickers

    def fetch_data(self):
        print(f"Fetching data for {len(self.tickers)} assets via Alpaca...")
        end_date = datetime.now() - timedelta(days=1)
        start_date = end_date - timedelta(days=252)
        
        api_key = getattr(config, 'ALPACA_API_KEY', os.getenv("ALPACA_API_KEY"))
        secret_key = getattr(config, 'ALPACA_SECRET_KEY', os.getenv("ALPACA_SECRET_KEY"))
        
        try:
            client = StockHistoricalDataClient(api_key, secret_key)
            request_params = StockBarsRequest(
                symbol_or_symbols=self.tickers,
                timeframe=TimeFrame.Day,
                start=start_date,
                end=end_date,
                feed=DataFeed.IEX
            )
            bars = client.get_stock_bars(request_params)
            return bars.df['close'].unstack(level=0).dropna(axis=1)
        except Exception as e:
            print(f"🚨 Data Fetch Error: {e}")
            return pd.DataFrame()

    def run_pipeline(self):
        data = self.fetch_data()
        
        if data.empty: 
            print("No data received. Aborting scan.")
            return []
        
        returns_data = data.pct_change().dropna()
        keys = returns_data.columns
        results = []
        
        print(f"Testing {len(keys)} assets for cointegration...")
        for i, j in combinations(range(len(keys)), 2):
            try:
                S1_ret, S2_ret = returns_data[keys[i]], returns_data[keys[j]]
                _, pvalue, _ = coint(S1_ret, S2_ret)
                
                if pvalue < 0.05:
                    P1, P2 = data[keys[i]], data[keys[j]]
                    res = sm.OLS(P2, sm.add_constant(P1)).fit()
                    spread = P2 - res.params[keys[i]] * P1
                    zscore = (spread.iloc[-1] - spread.mean()) / spread.std()
                    
                    if abs(zscore) > 2.2: 
                        signal = f"Short {keys[j]}, Long {keys[i]}" if zscore > 0 else f"Long {keys[j]}, Short {keys[i]}"
                        results.append({
                            "pair": f"{keys[i]} - {keys[j]}",
                            "z": round(zscore, 2),
                            "sig": signal,
                            "price_a": float(P1.iloc[-1]), # Save the closing price of asset A
                            "price_b": float(P2.iloc[-1])  # Save the closing price of asset B
                        })
            except: continue
        return sorted(results, key=lambda x: abs(x['z']), reverse=True)

if __name__ == "__main__":
    api_key = getattr(config, 'ALPACA_API_KEY', os.getenv("ALPACA_API_KEY"))
    secret_key = getattr(config, 'ALPACA_SECRET_KEY', os.getenv("ALPACA_SECRET_KEY"))
    is_paper = getattr(config, 'ALPACA_PAPER', os.getenv("ALPACA_PAPER", "True")) == "True"

    bot = StatArbPipeline()
    signals = bot.run_pipeline()
    
    executor = StatArbExecutor(api_key, secret_key, paper=is_paper)
    
    header = f"<b>📊 STAT ARB REPORT & EXECUTION</b>\nMode: {'PAPER' if is_paper else 'LIVE'}\nActionable: {len(signals)}\n" + ("="*15) + "\n"
    report_body = ""
    
    for s in signals[:5]:
        # --- FIX: We now pass the specific prices directly to the executor ---
        success, status = executor.execute_pair_trade(s['pair'], s['sig'], s['price_a'], s['price_b'])
        report_body += f"📈 <b>{s['pair']}</b>\nZ-Score: <code>{s['z']}</code>\nAction: {s['sig']}\nStatus: {status}\n" + ("-"*10) + "\n"
    
    if not report_body:
        report_body = "No actionable signals found."

    send_alert(header + report_body)