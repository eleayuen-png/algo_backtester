import time
import logging
import requests
import subprocess

import os
import sys

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# ✅ CLEAN ABSOLUTE IMPORTS (No sys.path.append hacks!)
import config
from core.notifier import notifier
from core.portfolio_monitor import get_portfolio_summary

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [COMMAND CENTER] %(message)s')
logger = logging.getLogger(__name__)

class TelegramCommandCenter:
    def __init__(self):
        self.token = getattr(config, 'TELEGRAM_TOKEN', None)
        self.chat_id = getattr(config, 'TELEGRAM_CHAT_ID', None)
        self.offset = 0
        
        if not self.token or not self.chat_id:
            logger.error("Telegram credentials missing in config.py. Exiting.")
            sys.exit(1)

    def get_updates(self):
        """Long-polling request to Telegram API"""
        url = f"https://api.telegram.org/bot{self.token}/getUpdates"
        params = {'timeout': 100, 'offset': self.offset}
        try:
            response = requests.get(url, params=params, timeout=105)
            return response.json()
        except Exception as e:
            logger.debug(f"Connection timeout/error (normal during long polling): {e}")
            return None

    def handle_commands(self):
        logger.info("🤖 Telegram Listener Started. Waiting for commands...")
        notifier.send_message("🟢 <b>Command Center Online</b>\nType /help to see available commands.")
        
        while True:
            updates = self.get_updates()
            if not updates or not updates.get('ok'):
                time.sleep(2)
                continue

            for result in updates.get('result', []):
                self.offset = result['update_id'] + 1
                message = result.get('message', {})
                text = message.get('text', '').strip()
                
                if not text:
                    continue
                    
                logger.info(f"Received Command: {text}")
                
                if text == '/help' or text == '/start':
                    welcome_msg = (
                        "🤖 <b>Command Center Online</b>\n"
                        "<b>Available Commands:</b>\n"
                        "📊 <code>/portfolio</code> - Live risk report\n"
                        "💱 <code>/cryptoarb</code> - Scan Funding Rates\n"
                        "⚖️ <code>/statarb</code> - Scan Cointegrated Pairs\n"
                        "🧪 <code>/alpha</code> - Fama-French (Equities)\n"
                        "🧪 <code>/alphacrypto</code> - Fama-French (Crypto)\n"
                        "📈 <code>/dashboard</code> - Launch UI"
                    )
                    notifier.send_message(welcome_msg)
                    
                # --- SYNCHRONOUS COMMANDS (Fast Execution) ---
                elif text == '/portfolio':
                    logger.info("Triggering Portfolio Report...")
                    try:
                        # Direct import executes instantly without needing a subprocess
                        summary = get_portfolio_summary()
                        notifier.send_message(summary)
                    except Exception as e:
                        notifier.send_message(f"❌ <b>Error:</b> {e}")
                
                # --- ASYNCHRONOUS SUBPROCESS COMMANDS (Using Absolute Paths) ---
                elif text == '/cryptoarb':
                    logger.info("Triggering Crypto Arbitrage Scanner...")
                    notifier.send_message("🔍 <i>Scanning global perpetual funding rates...</i>")
                    try:
                        script_path = os.path.join(ROOT_DIR, 'module_4_neutral', 'crypto_arbitrage_bot.py')
                        subprocess.Popen([sys.executable, script_path])
                    except Exception as e:
                        notifier.send_message(f"❌ <b>Error:</b> {e}")
                        
                elif text == '/statarb':
                    logger.info("Triggering Statistical Arbitrage Scanner...")
                    notifier.send_message("🔍 <i>Calculating Copula distributions for Stat Arb...</i>")
                    try:
                        script_path = os.path.join(ROOT_DIR, 'module_4_neutral', 'stat_arb_pipeline.py')
                        subprocess.Popen([sys.executable, script_path])
                    except Exception as e:
                        notifier.send_message(f"❌ <b>Error:</b> {e}")
                        
                elif text == '/alpha':
                    logger.info("Triggering Fama-French Alpha Analysis...")
                    notifier.send_message("🧪 <i>Running Fama-French 5-Factor regression...</i>")
                    try:
                        script_path = os.path.join(ROOT_DIR, 'module_5_infrastructure', 'fama_french_analysis.py')
                        subprocess.Popen([sys.executable, script_path, "--telegram"])
                    except Exception as e:
                        notifier.send_message(f"❌ <b>Error:</b> {e}")

                elif text == '/alphacrypto':
                    logger.info("Triggering Crypto Fama-French Alpha Analysis...")
                    notifier.send_message("🧪 <i>Running Fama-French regression on your CRYPTO portfolio...</i>\n(Note: Testing Crypto against traditional Equities Risk Factors)")
                    try:
                        script_path = os.path.join(ROOT_DIR, 'module_5_infrastructure', 'fama_french_analysis.py')
                        subprocess.Popen([sys.executable, script_path, "--telegram", "--crypto"])
                    except Exception as e:
                        notifier.send_message(f"❌ <b>Error:</b> Failed to launch Crypto Alpha Test.\n<code>{e}</code>")

                elif text == '/dashboard':
                    logger.info("Triggering Streamlit Dashboard...")
                    notifier.send_message("📈 <i>Booting Streamlit UI locally...</i>")
                    try:
                        script_path = os.path.join(ROOT_DIR, 'module_5_infrastructure', 'dashboard.py')
                        subprocess.Popen([sys.executable, "-m", "streamlit", "run", script_path])
                    except Exception as e:
                        notifier.send_message(f"❌ <b>Error:</b> {e}")
                        
                else:
                    notifier.send_message("❓ <i>Unknown command. Type /help to see options.</i>")

if __name__ == "__main__":
    center = TelegramCommandCenter()
    center.handle_commands()