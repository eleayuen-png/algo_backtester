@echo off
cd /d "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] PC Woke Up. Waiting 30 seconds for Docker and Wi-Fi to reconnect...
:: Windows 'timeout' command often breaks in background tasks. 'ping' is a bulletproof delay.
ping 127.0.0.1 -n 30 > nul

echo ======================================= >> cross_sectional_log.txt
echo Starting Monthly Rebalance %date% %time% >> cross_sectional_log.txt
echo ======================================= >> cross_sectional_log.txt

docker-compose run --rm quant_dashboard python module_4_neutral/cross_sectional_rebalance.py %*
docker-compose run --rm quant_dashboard python module_4_neutral/execute_cross_sectional.py >> cross_sectional_log.txt 2>&1

echo Finished Monthly Rebalance %date% %time% >> cross_sectional_log.txt