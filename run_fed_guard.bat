@echo off
title Quant Fed Guard Macro Overlay
cd "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] Fetching Macro-Economic Data from Federal Reserve...
docker-compose run --rm quant_dashboard python core/macro_overlay.py %*

echo.
echo ==========================================
echo Finished checking Treasury yields! Auto-closing in 10 seconds...
timeout /t 10 >nul