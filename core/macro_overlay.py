"""
Macro-Economic Overlay: Net Liquidity & Regime Trees
====================================================
Upgrades the "Fed Guard" to Institutional Standards.
1. Calculates Federal Reserve Net Liquidity: (WALCL - TGA - RRP).
2. Trains a Decision Tree Classifier on Macro variables to detect hidden crash regimes.
3. Overrides the Portfolio's gross exposure if a severe liquidity drain is detected.
"""

import os
import sys
import json
import logging
import warnings
import pandas as pd
import numpy as np
import yfinance as yf
import pandas_datareader.data as web
from datetime import datetime, timedelta
from sklearn.tree import DecisionTreeClassifier

import os
import sys

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [FED GUARD] %(message)s')

# ✅ CLEAN ABSOLUTE IMPORTS (No sys.path.append hacks!)
try:
    from core.notifier import notifier
except ImportError:
    logging.warning("Notifier module not found. Telegram alerts disabled.")
    notifier = None

def run_fed_guard():
    logging.info("Fetching Macroeconomic Data from FRED & Yahoo Finance...")
    
    try:
        # Fetch the last 5 years to train the Decision Tree
        end_date = datetime.now()
        start_date = end_date - timedelta(days=5 * 365)
        
        # FRED TICKERS:
        # WALCL = Total Assets (Millions)
        # WTREGEN = Treasury General Account (Millions)
        # RRPONTSYD = Reverse Repo (Billions)
        # T10Y2Y = 10Y-2Y Yield Spread
        fred_symbols = ['WALCL', 'WTREGEN', 'RRPONTSYD', 'T10Y2Y']
        
        logging.info("Downloading Balance Sheet, TGA, Reverse Repo, and Yield Curve...")
        fred_df = web.DataReader(fred_symbols, 'fred', start_date, end_date)
        spy_df = yf.download("SPY", start=start_date, end=end_date, progress=False)
        
        # Merge data. FRED updates weekly for WALCL/TGA, so we Forward Fill to daily.
        df = pd.DataFrame(index=spy_df.index)
        df['SPY_Close'] = spy_df['Close']
        df = df.join(fred_df).ffill().dropna()
        
        # --- CALCULATE FED NET LIQUIDITY ---
        # Convert Millions to Billions for accurate subtraction
        df['WALCL_B'] = df['WALCL'] / 1000
        df['WTREGEN_B'] = df['WTREGEN'] / 1000
        df['Net_Liquidity'] = df['WALCL_B'] - df['WTREGEN_B'] - df['RRPONTSYD']
        
        # Feature Engineering for the AI Tree
        df['Net_Liq_ROC'] = df['Net_Liquidity'].pct_change(20) # 1-Month Rate of Change
        df['SPY_Trend'] = df['SPY_Close'].pct_change(20)
        df['Yield_Curve'] = df['T10Y2Y']
        
        df = df.dropna()
        
        # TARGET DEFINITION: Will SPY drop more than 3% in the next 10 days? (Crash Regime)
        df['Future_Return'] = df['SPY_Close'].shift(-10) / df['SPY_Close'] - 1
        df['Target_Crash'] = np.where(df['Future_Return'] < -0.03, 1, 0)
        
        train_df = df.dropna()
        X = train_df[['Net_Liq_ROC', 'Yield_Curve', 'SPY_Trend']]
        y = train_df['Target_Crash']
        
        # --- TRAIN THE REGIME TREE ---
        logging.info("Training Tree-Based Macro Regime Classifier...")
        # max_depth=3 prevents overfitting. class_weight='balanced' forces it to care about rare crashes.
        tree_model = DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=42)
        tree_model.fit(X, y)
        
        # Evaluate Today's Macro Environment
        today_features = df[['Net_Liq_ROC', 'Yield_Curve', 'SPY_Trend']].iloc[-1:]
        is_danger_regime = bool(tree_model.predict(today_features)[0] == 1)
        
        latest_liq = df['Net_Liquidity'].iloc[-1]
        latest_liq_roc = df['Net_Liq_ROC'].iloc[-1]
        latest_yc = df['Yield_Curve'].iloc[-1]
        
        # --- UPDATE STATE MEMORY ---
        # We save this as 'inverted_yield_curve' to maintain backward compatibility
        # with live_trader.py without needing to rewrite the execution engine!
        state = {
            't10y2y_value': latest_yc,
            'net_liquidity_B': latest_liq,
            'liquidity_roc': latest_liq_roc,
            'inverted_yield_curve': is_danger_regime, # The Master VETO key
            'last_updated': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        state_file = os.path.join(ROOT_DIR, 'macro_state.json')
        prev_danger = False
        
        if os.path.exists(state_file):
            with open(state_file, 'r') as f:
                prev_state = json.load(f)
                prev_danger = prev_state.get('inverted_yield_curve', False)
                
        with open(state_file, 'w') as f:
            json.dump(state, f)
            
        logging.info(f"Fed Net Liquidity: ${latest_liq:,.2f} Billion (1-Mo Change: {latest_liq_roc:.2%})")
        logging.info(f"Yield Curve (T10Y2Y): {latest_yc:.2f}%")
        
        # --- TELEGRAM ALERTS ---
        if notifier:
            if is_danger_regime and not prev_danger:
                msg = (
                    f"🏛️ <b>FED GUARD: MACRO DANGER DETECTED</b> 🏛️\n\n"
                    f"<b>Regime Tree Status:</b> 🔴 CRASH PROBABILITY HIGH\n"
                    f"<b>Net Liquidity:</b> ${latest_liq:,.0f}B ({latest_liq_roc:.2%} 1Mo)\n"
                    f"<b>Yield Curve:</b> {latest_yc:.2f}%\n\n"
                    f"<i>The Macro ML Tree has detected a liquidity drain. Halving Portfolio Max Gross Exposure to 50%.</i>"
                )
                notifier.send_message(msg)
                logging.warning("DANGER REGIME DETECTED. Defensive mode activated.")
                
            elif not is_danger_regime and prev_danger:
                msg = (
                    f"🏛️ <b>FED GUARD: CONDITIONS NORMALIZED</b> 🏛️\n\n"
                    f"<b>Regime Tree Status:</b> 🟢 SAFE\n"
                    f"<b>Net Liquidity:</b> ${latest_liq:,.0f}B\n"
                    f"<i>Liquidity conditions improving. Restoring Max Gross Exposure to 100%.</i>"
                )
                notifier.send_message(msg)
                logging.info("Macro regime normalized. Defensive mode deactivated.")
                
            else:
                if is_danger_regime:
                    logging.warning("Macro danger regime persists. Defensive mode sustained.")
                else:
                    logging.info("Macro conditions safe. Operations nominal.")

    except Exception as e:
        logging.error(f"Failed to execute Macro Overlay: {e}")

if __name__ == "__main__":
    run_fed_guard()