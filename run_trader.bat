@echo off
title Quant Equities Trader
cd /d "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] PC Woke Up. Waiting 30 seconds for Docker and Wi-Fi to reconnect...
:: Windows 'timeout' command often breaks in background tasks. 'ping' is a bulletproof delay.
ping 127.0.0.1 -n 30 > nul

echo [%date% %time%] Running Live Equities Trader...
docker-compose run --rm quant_dashboard python execution/live_trader.py

echo.
echo ==========================================
echo [%date% %time%] Execution finished or crashed.
:: Removed 'pause' and 'timeout' to ensure Task Scheduler can exit the process cleanly.

:: Pause added specifically for manual debugging!
