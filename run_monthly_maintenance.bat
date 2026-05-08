@echo off
cd /d "C:\AlgoTrading\algo_backtester"

echo Running Monthly Universe Fetch...
docker-compose run --rm quant_dashboard python data/fetch_universe.py

echo Running Monthly HRP Reallocation...
docker-compose run --rm quant_dashboard python core/hrp_allocator.py

echo Running Ensemble Machine Learning...
docker-compose run --rm quant_dashboard python ml_models/train_ensemble.py
docker-compose run --rm quant_dashboard python ml_models/train_ensemble_crypto.py

echo Monthly Maintenance Complete!