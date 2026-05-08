@echo off
cd /d "C:\AlgoTrading\algo_backtester"

echo ======================================= >> cross_sectional_log.txt
echo Starting Monthly Rebalance %date% %time% >> cross_sectional_log.txt
echo ======================================= >> cross_sectional_log.txt

docker-compose run --rm quant_dashboard python module_4_neutral/cross_sectional_rebalance.py %*
docker-compose run --rm quant_dashboard python module_4_neutral/execute_cross_sectional.py >> cross_sectional_log.txt 2>&1

echo Finished Monthly Rebalance %date% %time% >> cross_sectional_log.txt