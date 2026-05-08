@echo off
cd /d "C:\AlgoTrading\algo_backtester"
echo Restarting Telegram Listener in Docker...
docker-compose restart quant_telegram_bot
echo Telegram Bot is now running in the background!