@echo off
title Quant Fed Guard Macro Overlay
cd /d "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] PC Woke Up. Waiting 30 seconds for Docker and Wi-Fi to reconnect...
:: Windows 'timeout' command often breaks in background tasks. 'ping' is a bulletproof delay.
ping 127.0.0.1 -n 30 > nul

echo [%date% %time%] Fetching Macro-Economic Data from Federal Reserve...
docker-compose run --rm quant_dashboard python core/macro_overlay.py %*

echo.
echo ==========================================
echo Finished checking Treasury yields!
:: Removed 'timeout' to prevent the background task from hanging in memory.