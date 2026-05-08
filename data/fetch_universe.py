"""
Asset Universe Fetcher
======================
Connects to Alpaca and downloads every single active, 
tradeable US Equity and ETF into a .txt file.
"""

import os
import logging
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass, AssetStatus
import config

logging.basicConfig(level=logging.INFO, format='%(message)s')

def fetch_all_tradeable_tickers():
    api_key = getattr(config, 'ALPACA_API_KEY', None)
    secret_key = getattr(config, 'ALPACA_SECRET_KEY', None)
    
    if not api_key or api_key == 'YOUR_ALPACA_API_KEY_HERE':
        logging.error("Please set your Alpaca API keys in config.py first.")
        return

    logging.info("Connecting to Alpaca Exchange servers...")
    client = TradingClient(api_key, secret_key, paper=True)

    # Request all active US Equities (this includes ETFs)
    req = GetAssetsRequest(
        asset_class=AssetClass.US_EQUITY,
        status=AssetStatus.ACTIVE
    )
    
    logging.info("Downloading master asset list...")
    assets = client.get_all_assets(req)
    
    # Filter for assets that are actually tradeable and fractionable (optional)
    tradeable_tickers = []
    for asset in assets:
        if asset.tradable and not asset.fractionable: # Keep standard assets
             tradeable_tickers.append(asset.symbol)
             
        elif asset.tradable and asset.fractionable:
             tradeable_tickers.append(asset.symbol)

    # Sort alphabetically
    tradeable_tickers.sort()

    # Save to file
    filename = "all_us_tickers.txt"
    with open(filename, "w") as f:
        f.write("# Total Alpaca Tradeable US Equities & ETFs\n")
        f.write(f"# Total Count: {len(tradeable_tickers)}\n\n")
        for ticker in tradeable_tickers:
            f.write(f"{ticker}\n")

    logging.info(f"SUCCESS! {len(tradeable_tickers)} tickers saved to {filename}")
    logging.info("You can now run: python cross_sectional_rebalance.py")

if __name__ == "__main__":
    fetch_all_tradeable_tickers()