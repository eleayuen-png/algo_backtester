@echo off
cd /d "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] PC Woke Up. Waiting 30 seconds for Docker and Wi-Fi to reconnect...
:: Windows 'timeout' command often breaks in background tasks. 'ping' is a bulletproof delay.
ping 127.0.0.1 -n 30 > nul

echo Running Live Crypto Trader...
docker-compose run --rm quant_dashboard python execution/live_crypto_trader.py

echo.
echo ==========================================
echo Execution finished or crashed. Read the logs above!
:: Pause added specifically for manual debugging!
