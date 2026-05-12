@echo off
title Quant Monthly Maintenance
cd /d "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] PC Woke Up. Waiting 30 seconds for Docker and Wi-Fi to reconnect...
:: Windows 'timeout' command often breaks in background tasks. 'ping' is a bulletproof delay.
ping 127.0.0.1 -n 30 > nul

echo [%date% %time%] Starting Monthly Universe Fetch...
docker-compose run --rm quant_dashboard python data/fetch_universe.py

echo [%date% %time%] Starting Monthly HRP Reallocation...
docker-compose run --rm quant_dashboard python core/hrp_allocator.py

echo [%date% %time%] Starting Ensemble Machine Learning Training...
docker-compose run --rm quant_dashboard python ml_models/train_ensemble.py
docker-compose run --rm quant_dashboard python ml_models/train_ensemble_crypto.py

echo [%date% %time%] Monthly Maintenance Complete!
:: Removed 'timeout' or 'pause' to ensure Task Scheduler can exit the process cleanly.