"""
Crypto Funding Rate Arbitrage Bot (Local Simulator)
===================================================
Scans Bybit's public Perpetual Futures markets for high funding rates.
Since API execution is restricted by KYC, this script runs in a 
"Local Mock Execution" mode to simulate the arbitrage trades.

UPGRADE: Now prints a step-by-step Manual Execution Guide for the user.
"""

import os
import sys

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import ccxt
import pandas as pd
import time
import logging

# --- SENIOR QUANT UPGRADE: TELEGRAM NOTIFIER ---
from core.notifier import notifier

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [ARBITRAGE] %(message)s')

class FundingRateArbitrage:
    # Changed default exchange to OKX (friendly to HK public data requests)
    def __init__(self, exchange_id='okx', min_apr_target=0.20):
        self.min_apr_target = min_apr_target
        
        logging.info(f"Initializing {exchange_id.upper()} in Public Read-Only Mode (No API Keys needed)...")
        
        exchange_class = getattr(ccxt, exchange_id)
        
        # Initialize Futures Client (Public Data)
        self.exchange = exchange_class({
            'enableRateLimit': True,
            'options': {'defaultType': 'swap'} # 'swap' is the universal CCXT term for perpetuals
        })
        
        # Initialize Spot Client (Public Data)
        self.spot_exchange = exchange_class({
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        })

    def scan_market_yields(self):
        """Scans the entire futures market using public API endpoints."""
        logging.info(f"Scanning {self.exchange.name} for high funding rates...")
        
        try:
            self.exchange.load_markets()
            
            # --- SENIOR QUANT FIX: LOAD SPOT MARKETS TO CROSS-REFERENCE ---
            self.spot_exchange.load_markets()
            
            funding_rates = []
            
            for symbol, market in self.exchange.markets.items():
                # Filter for USDT-margined perpetual futures
                if market.get('linear') and market.get('swap') and market.get('quote') == 'USDT':
                    
                    # --- SENIOR QUANT FIX: THE SPOT EXISTENCE CHECK ---
                    # We cannot hedge if the Spot asset doesn't exist on this exchange!
                    base_asset = symbol.split('/')[0]
                    spot_symbol = f"{base_asset}/USDT"
                    
                    if spot_symbol not in self.spot_exchange.markets:
                        continue
                        
                    try:
                        # Fetch public funding rate (No KYC required)
                        funding = self.exchange.fetch_funding_rate(symbol)
                        current_rate = funding['fundingRate']
                        
                        if current_rate is None:
                            continue
                            
                        # Annualize the 8-hour rate (3 periods * 365 days)
                        annualized_apr = current_rate * 3 * 365
                        
                        funding_rates.append({
                            'Symbol': symbol,
                            'Current_Rate': current_rate,
                            'APR': annualized_apr
                        })
                    except Exception:
                        continue 
                        
            df = pd.DataFrame(funding_rates).dropna()
            if df.empty:
                return df
                
            df = df.sort_values(by='APR', ascending=False)
            return df
            
        except Exception as e:
            logging.error(f"Failed to scan market: {e}")
            return pd.DataFrame()

    def execute_local_paper_trade(self, symbol: str, current_rate: float, capital_allocation: float):
        """
        Simulates the Delta-Neutral Hedge locally and sends a guide to Telegram.
        """
        base_asset = symbol.split('/')[0]
        spot_symbol = f"{base_asset}/USDT"
        
        logging.info(f"\n🚨 ARBITRAGE OPPORTUNITY FOUND: {symbol} 🚨")
        logging.info(f"Simulating a ${capital_allocation:,.2f} USD Delta-Neutral Hedge...")
        
        try:
            # 1. Fetch current public prices
            spot_ticker = self.spot_exchange.fetch_ticker(spot_symbol)
            futures_ticker = self.exchange.fetch_ticker(symbol)
            
            # 2. Use Ask for buying Spot, Bid for selling Futures (realistic slippage)
            spot_price = spot_ticker.get('ask', spot_ticker.get('last'))
            futures_price = futures_ticker.get('bid', futures_ticker.get('last'))
            
            if not spot_price or not futures_price:
                logging.error("Could not fetch valid bid/ask prices.")
                return
            
            # 3. Calculate exact quantities
            spot_qty = capital_allocation / spot_price
            futures_qty = capital_allocation / futures_price
            
            # 4. Calculate Expected Yield
            daily_yield_usd = capital_allocation * (current_rate * 3)
            
            # --- BUILD TELEGRAM REPORT ---
            report_msg = (
                f"🚨 <b>ARBITRAGE OPPORTUNITY: {symbol}</b> 🚨\n\n"
                f"<b>Capital:</b> ${capital_allocation * 2:,.2f} Total (${capital_allocation:,.2f}/leg)\n"
                f"<b>[LEG 1 - SPOT]:</b> BUY {spot_qty:.4f} {base_asset} @ ${spot_price:,.4f}\n"
                f"<b>[LEG 2 - FUTURES]:</b> SHORT {futures_qty:.4f} {base_asset} @ ${futures_price:,.4f}\n\n"
                f"<b>Expected Yield:</b> ~${daily_yield_usd:.2f} USD per day\n"
                f"➖➖➖➖➖➖➖➖➖➖➖➖\n"
                f"📱 <b>MANUAL EXECUTION GUIDE</b>\n"
                f"<b>1. FUNDING:</b> Transfer ${capital_allocation:,.2f} to Spot, ${capital_allocation:,.2f} to Futures.\n"
                f"<b>2. SPOT:</b> Market BUY {spot_qty:.4f} {base_asset} ({spot_symbol}).\n"
                f"<b>3. FUTURES:</b> Set 1x Isolated Leverage. Market SHORT {futures_qty:.4f} {base_asset} ({symbol})."
            )
            
            # Print to local console (stripping HTML tags for readability)
            clean_print = report_msg.replace("<b>", "").replace("</b>", "")
            print("\n" + "="*50)
            print(clean_print)
            print("="*50 + "\n")
            
            # Send to Telegram
            notifier.send_message(report_msg)
            logging.info("Execution report successfully sent to Telegram!")
            
        except Exception as e:
            logging.error(f"Local simulation failed: {e}")

if __name__ == "__main__":
    # Initialize the local simulator using OKX
    arb_bot = FundingRateArbitrage(exchange_id='okx', min_apr_target=0.15)
    yields_df = arb_bot.scan_market_yields()
    
    if not yields_df.empty:
        print("\n--- TOP 5 HIGHEST PAYING CRYPTO YIELDS (OKX) ---")
        top_yields = yields_df.head(5).copy()
        top_yields['APR_Pct'] = top_yields['APR'].apply(lambda x: f"{x*100:.2f}%")
        print(top_yields[['Symbol', 'APR_Pct']])
        
        best_opportunity = yields_df.iloc[0]
        
        if best_opportunity['APR'] > arb_bot.min_apr_target:
            # 準備傳送到 Telegram 的前 5 大名單
            telegram_msg = ["💱 <b>TOP CRYPTO FUNDING RATES FOUND</b>\n"]
            for _, row in top_yields.iterrows():
                telegram_msg.append(f"<b>{row['Symbol']}</b> | APR: {row['APR_Pct']}")
            notifier.send_message("\n".join(telegram_msg))
            
            # Pass the current_rate directly to save API calls
            arb_bot.execute_local_paper_trade(
                symbol=best_opportunity['Symbol'], 
                current_rate=best_opportunity['Current_Rate'],
                capital_allocation=1000
            )
        else:
            # 修改為發送到 Telegram 的待命訊息
            msg = f"💱 <b>Crypto Arbitrage:</b> Highest yield ({best_opportunity['APR']*100:.2f}%) is below {arb_bot.min_apr_target*100:.0f}% target. Standing by."
            logging.info(msg.replace("<b>", "").replace("</b>", ""))
            notifier.send_message(msg)
    else:
        # 如果完全沒有抓到資料的防呆回報
        msg = "💱 <b>Crypto Arbitrage:</b> No valid perpetual futures funding rates found today."
        logging.info(msg.replace("<b>", "").replace("</b>", ""))
        notifier.send_message(msg)