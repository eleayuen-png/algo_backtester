@echo off
cd "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] Waking up to scan for Arbitrage Yields... 
docker-compose run --rm quant_dashboard python module_4_neutral/crypto_arbitrage_bot.py

echo.
echo ==========================================
echo Finished scanning! Auto-closing in 10 seconds...
timeout /t 10 >nul