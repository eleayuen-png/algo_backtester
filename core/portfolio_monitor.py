"""
Live Portfolio & Risk Monitor
=============================
Fetches all current holdings from Alpaca and calculates 
live risk exposure and Unrealized PnL.

UPGRADE: Added HTML escaping to prevent Telegram 400 Bad Request errors.
"""

import logging
import html  # <-- NEW IMPORT for safety
from alpaca.trading.client import TradingClient
import config

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def get_portfolio_summary() -> str:
    """Fetches Alpaca data and returns a formatted HTML string for Telegram."""
    api_key = getattr(config, 'ALPACA_API_KEY', None)
    secret_key = getattr(config, 'ALPACA_SECRET_KEY', None)
    
    if not api_key or api_key == 'YOUR_KEY':
        return "❌ <b>ERROR:</b> API keys not set in config.py"

    try:
        client = TradingClient(api_key, secret_key, paper=True)
        account = client.get_account()
        
        total_equity = float(account.equity)
        cash = float(account.cash)
        buying_power = float(account.buying_power)
        positions = client.get_all_positions()
        
        lines = []
        lines.append("📊 <b>LIVE PORTFOLIO & RISK REPORT</b>")
        lines.append("════════════════════════")
        lines.append(f"<b>Total Equity:</b> ${total_equity:,.2f}")
        lines.append(f"<b>Cash Balance:</b> ${cash:,.2f}")
        lines.append(f"<b>Buying Power:</b> ${buying_power:,.2f}")
        lines.append("════════════════════════")
        
        if not positions:
            lines.append("Status: <b>FLAT</b> (No open positions).")
            return "\n".join(lines)
            
        total_exposure = 0.0
        
        for p in positions:
            # Escape the symbol just in case it has special characters (like / or &)
            symbol = html.escape(p.symbol)
            side = p.side.upper()
            qty = float(p.qty)
            market_val = float(p.market_value)
            pnl = float(p.unrealized_pl)
            risk_pct = (abs(market_val) / total_equity) * 100
            total_exposure += abs(market_val)
            
            icon = "🟢" if side == "LONG" else "🔴"
            
            lines.append(f"{icon} <b>{symbol}</b> ({side})")
            lines.append(f"   Qty: {qty:,.4f} | Val: ${abs(market_val):,.2f}")
            lines.append(f"   PnL: ${pnl:,.2f} | Risk: {risk_pct:.1f}%")
            lines.append("--------------------------------")
            
        lines.append(f"<b>Gross Exposure:</b> ${total_exposure:,.2f} ({(total_exposure/total_equity)*100:.1f}%)")
        return "\n".join(lines)
        
    except Exception as e:
        logger.error(f"Failed to fetch portfolio: {e}")
        # Escape the error message itself so symbols like < or > in the error don't break the bot
        safe_error = html.escape(str(e))
        return f"❌ <b>ERROR:</b> Failed to connect to Alpaca API.\n<code>{safe_error}</code>"

if __name__ == "__main__":
    summary = get_portfolio_summary()
    print(summary)