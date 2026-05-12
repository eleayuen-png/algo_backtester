@echo off
title Restart Telegram Listener
cd /d "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] PC Woke Up. Waiting 30 seconds for Docker and Wi-Fi to reconnect...
:: Windows 'timeout' command often breaks in background tasks. 'ping' is a bulletproof delay.
ping 127.0.0.1 -n 30 > nul

echo [%date% %time%] Restarting Telegram Listener in Docker...
docker-compose restart telegram_bot

echo [%date% %time%] Telegram Bot is now running in the background!
:: No pause or timeout at the end to ensure the task exits cleanly in Task Scheduler.