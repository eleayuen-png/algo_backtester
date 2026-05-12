@echo off
title Launch Quant Dashboard
cd /d "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] Starting Streamlit Dashboard in Docker...
docker-compose up -d quant_dashboard

echo.
echo Waiting 3 seconds for the server to spin up...
ping 127.0.0.1 -n 4 > nul

echo Opening browser to http://localhost:8501 ...
start http://localhost:8501

:: Exits cleanly so no terminal window stays open
exit