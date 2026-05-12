@echo off
cd /d "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] PC Woke Up. Waiting 30 seconds for Docker and Wi-Fi to reconnect...
:: Windows 'timeout' command often breaks in background tasks. 'ping' is a bulletproof delay.
ping 127.0.0.1 -n 30 > nul

echo [%date% %time%] Waking up to scan for Arbitrage Yields... 
docker-compose run --rm quant_dashboard python module_4_neutral/crypto_arbitrage_bot.py

echo.
echo ==========================================
echo Finished scanning!
:: Removed the 'timeout' at the end because background tasks don't have a visible window anyway.