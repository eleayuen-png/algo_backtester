@echo off
:: 1. Force the directory to ensure config.py and other modules are found
cd /d "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] PC Woke Up. Waiting 30 seconds for Docker and Wi-Fi to reconnect...
:: Windows 'timeout' command often breaks in background tasks. 'ping' is a bulletproof delay.
ping 127.0.0.1 -n 30 > nul

echo [%date% %time%] Waking up to scan for Statistical Arbitrage Pairs... > stat_arb_debug.txt

:: --- SENIOR QUANT FIX: Route execution through Docker to access statsmodels and other institutional libraries ---
docker-compose run --rm quant_dashboard python module_4_neutral/stat_arb_pipeline.py >> stat_arb_debug.txt 2>&1

:: Note: We removed 'timeout' because it can cause 'Access Denied' errors in background tasks
echo [%date% %time%] Scan Complete. >> stat_arb_debug.txt