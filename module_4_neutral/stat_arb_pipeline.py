import os
import sys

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

    def execute_pair_trade(self, pair_str, signal):
        """
        Parses signal like 'Short MU, Long LRCX' and places orders.
        """
        try:
            # Parse symbols from pair string "LRCX - MU"
            assets = pair_str.split(" - ")
            
            # Identify which is long and which is short based on signal text
            side_a = OrderSide.BUY if "Long " + assets[0] in signal else OrderSide.SELL
            side_b = OrderSide.BUY if "Long " + assets[1] in signal else OrderSide.SELL
            
            print(f"🚀 Executing Trade: {assets[0]} ({side_a}) & {assets[1]} ({side_b})")
            
            for asset, side in zip(assets, [side_a, side_b]):
                # Calculate quantity based on $1000 allocation per leg
                order_data = MarketOrderRequest(
                    symbol=asset,
                    notional=self.allocation_per_pair / 2,
                    side=side,
                    time_in_force=TimeInForce.GTC
                )
                self.trading_client.submit_order(order_data)
                
            return True
        except Exception as e:
            print(f"🚨 Execution Error for {pair_str}: {e}")
            return False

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
        api_key = os.getenv("ALPACA_API_KEY")
        secret_key = os.getenv("ALPACA_SECRET_KEY")
        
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
        if data.empty: return []
        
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
                    
                    if abs(zscore) > 2.2: # Using 2.2 for higher conviction entries
                        signal = f"Short {keys[j]}, Long {keys[i]}" if zscore > 0 else f"Long {keys[j]}, Short {keys[i]}"
                        results.append({
                            "pair": f"{keys[i]} - {keys[j]}",
                            "z": round(zscore, 2),
                            "sig": signal
                        })
            except: continue
        return sorted(results, key=lambda x: abs(x['z']), reverse=True)

if __name__ == "__main__":
    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    is_paper = os.getenv("ALPACA_PAPER", "True") == "True"

    bot = StatArbPipeline()
    signals = bot.run_pipeline()
    
    executor = StatArbExecutor(api_key, secret_key, paper=is_paper)
    
    header = f"<b>📊 STAT ARB REPORT & EXECUTION</b>\nMode: {'PAPER' if is_paper else 'LIVE'}\nActionable: {len(signals)}\n" + ("="*15) + "\n"
    report_body = ""
    
    # Execute and Report on top 5 most extreme pairs only to avoid over-exposure
    for s in signals[:5]:
        success = executor.execute_pair_trade(s['pair'], s['sig'])
        status = "✅ Ordered" if success else "❌ Failed"
        report_body += f"📈 <b>{s['pair']}</b>\nZ-Score: <code>{s['z']}</code>\nAction: {s['sig']}\nStatus: {status}\n" + ("-"*10) + "\n"
    
    if not report_body:
        report_body = "No actionable signals found."

    send_alert(header + report_body)