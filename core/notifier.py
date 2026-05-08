"""
Telegram Notification Module
============================
Sends live trade alerts and critical errors directly to your phone.
Supports long message splitting and HTML/Plain-text fallbacks.
"""

import requests
import logging
import config
import time

logger = logging.getLogger(__name__)

class TelegramNotifier:
    def __init__(self):
        self.token = getattr(config, 'TELEGRAM_TOKEN', None)
        self.chat_id = getattr(config, 'TELEGRAM_CHAT_ID', None)
        self.is_active = bool(self.token and self.chat_id)
        
        if not self.is_active:
            logger.warning("Telegram credentials not found in config.py. Alerts disabled.")

    def _split_text(self, text: str, max_length: int = 4000) -> list:
        """
        Splits a long message into chunks that Telegram can handle.
        Attempts to split at newlines to keep the report readable.
        """
        if len(text) <= max_length:
            return [text]
            
        chunks = []
        while text:
            if len(text) <= max_length:
                chunks.append(text)
                break
            
            # Find the last newline character within the limit to avoid cutting a line in half
            split_at = text.rfind('\n', 0, max_length)
            if split_at == -1:
                split_at = max_length # Forced cut if no newline found
            
            chunks.append(text[:split_at])
            text = text[split_at:].lstrip()
            
        return chunks

    def send_message(self, text: str) -> bool:
        """Sends a text message via Telegram Bot API with splitting and fallback logic."""
        if not self.is_active:
            return False
            
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        
        # --- THE FIX: Split text into manageable chunks ---
        chunks = self._split_text(text)
        
        success = True
        for i, chunk in enumerate(chunks):
            payload = {
                "chat_id": self.chat_id,
                "text": chunk,
                "parse_mode": "HTML"
            }
            
            try:
                response = requests.post(url, json=payload, timeout=15)
                
                # --- HTML FALLBACK ---
                if response.status_code == 400:
                    error_json = response.json()
                    desc = error_json.get("description", "").lower()
                    
                    # If HTML is broken, or it's still too long, try sending as plain text
                    if "entities" in desc or "bad request" in desc:
                        logger.warning(f"Formatting failed in chunk {i+1}. Falling back to plain text.")
                        payload.pop("parse_mode")
                        response = requests.post(url, json=payload, timeout=15)
                
                if response.status_code != 200:
                    logger.error(f"Telegram API Error (Chunk {i+1}): {response.text}")
                    success = False
                
                # Small delay between chunks to avoid Telegram rate limits
                if len(chunks) > 1:
                    time.sleep(0.2)
                    
            except Exception as e:
                logger.error(f"Failed to send Telegram message chunk {i+1}: {e}")
                success = False
                
        return success

    def alert_trade(self, side: str, qty: float, symbol: str, limit_price: float, atr: float):
        icon = "🟢" if side.upper() == "BUY" else "🔴"
        msg = (
            f"{icon} <b>TRADE ALERT</b>\n\n"
            f"<b>Action:</b> {side.upper()} {abs(qty)}\n"
            f"<b>Asset:</b> {symbol}\n"
            f"<b>Limit Price:</b> ${limit_price:,.4f}\n"
            f"<b>Volatility (ATR):</b> ${atr:,.2f}"
        )
        self.send_message(msg)
        
    def alert_killswitch(self, drawdown: float):
        msg = (
            f"🚨 <b>CRITICAL RISK ALERT</b> 🚨\n\n"
            f"Drawdown Limit Reached: {drawdown:.2%}\n"
            f"All positions are being liquidated immediately to protect capital."
        )
        self.send_message(msg)

notifier = TelegramNotifier()