@echo off
cd /d "C:\AlgoTrading\algo_backtester"

echo Running Live Crypto Trader...
docker-compose run --rm quant_dashboard python execution/live_crypto_trader.py

echo.
echo ==========================================
echo Execution finished or crashed. Read the logs above!
pause