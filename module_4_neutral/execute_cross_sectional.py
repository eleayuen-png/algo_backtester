"""
import sys
from pathlib import Path

# Add root directory to path for module imports
ROOT_DIR = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(ROOT_DIR))

Cross-Sectional Execution Handler
=================================
Reads the target portfolio and executes the Market-Neutral hedge via Alpaca.
UPGRADE: Uses a stateful JSON memory file so it only closes its own positions 
and doesn't accidentally liquidate trades made by the Daily Live Trader.
"""

import os
import sys

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd
import logging
import json
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def execute_market_neutral_rebalance():
    api_key = getattr(config, 'ALPACA_API_KEY', None)
    secret_key = getattr(config, 'ALPACA_SECRET_KEY', None)
    
    if not api_key or api_key == 'YOUR_KEY':
        logging.error("Alpaca keys not found. Exiting.")
        return

    client = TradingClient(api_key, secret_key, paper=True)
    account = client.get_account()
    equity = float(account.equity)
    
    # We allocate 30% of our total equity to this Market-Neutral strategy
    strategy_capital = equity * 0.30 
    
    target_file = "cross_sectional_targets.csv"
    state_file = "cross_sectional_memory.json"  # THE BOT'S NOTEBOOK
    
    if not os.path.exists(target_file):
        logging.error("Target portfolio not found. Run cross_sectional_rebalance.py first.")
        return
        
    targets = pd.read_csv(target_file, index_col=0)
    num_positions = len(targets)
    capital_per_position = strategy_capital / num_positions
    
    logging.info(f"Allocating ${capital_per_position:,.2f} per asset across {num_positions} assets...")
    
    # Load memory of what THIS bot owns
    if os.path.exists(state_file):
        with open(state_file, 'r') as f:
            cs_owned_tickers = json.load(f)
    else:
        cs_owned_tickers = []
    
    # 1. Close ONLY orphaned positions that belong to this specific bot
    current_positions = {p.symbol: p for p in client.get_all_positions()}
    
    for symbol in cs_owned_tickers:
        if symbol not in targets.index and symbol in current_positions:
            logging.info(f"Closing old Cross-Sectional position: {symbol}")
            try:
                client.close_position(symbol)
            except Exception as e:
                logging.warning(f"Could not close {symbol}: {e}")
            
    # 2. Execute New Target Portfolio
    new_cs_memory = []
    
    for symbol, row in targets.iterrows():
        direction = row['Direction']
        price = row['Close_Price']
        
        target_qty = int(capital_per_position / price)
        if target_qty == 0: continue
        
        side = OrderSide.BUY if direction == 'LONG' else OrderSide.SELL
        
        # Check if we already hold it
        if symbol in current_positions:
            current_qty = float(current_positions[symbol].qty)
            if (current_qty > 0 and direction == 'LONG') or (current_qty < 0 and direction == 'SHORT'):
                new_cs_memory.append(symbol)
                continue # Already holding correct direction
            else:
                client.close_position(symbol) # Flip position
                
        try:
            req = MarketOrderRequest(
                symbol=symbol,
                qty=target_qty,
                side=side,
                time_in_force=TimeInForce.DAY
            )
            client.submit_order(req)
            logging.info(f"Executed {side.name} {target_qty} {symbol}")
            new_cs_memory.append(symbol) # Write successful trade into notebook
        except Exception as e:
            logging.error(f"Failed to execute {symbol}: {e}")
            
    # 3. Save memory for next month
    with open(state_file, 'w') as f:
        json.dump(new_cs_memory, f)
        
    logging.info("Market-Neutral Rebalance Complete. Memory updated.")

if __name__ == "__main__":
    execute_market_neutral_rebalance()