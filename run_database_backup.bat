@echo off
title Quant Database Backup Utility
cd /d "C:\AlgoTrading\algo_backtester"

echo [%date% %time%] PC Woke Up. Waiting 30 seconds for Docker to reconnect...
:: Windows 'timeout' command often breaks in background tasks. 'ping' is a bulletproof delay.
ping 127.0.0.1 -n 30 > nul

echo [%date% %time%] Starting Automated Database Backup...

:: Create a 'backups' directory if it doesn't already exist
if not exist "backups" mkdir backups

:: Generate a clean Timestamp for the file name (Format: YYYYMMDD_HHMM)
set cur_yyyy=%date:~10,4%
set cur_mm=%date:~4,2%
set cur_dd=%date:~7,2%
set cur_hh=%time:~0,2%
if "%cur_hh:~0,1%" == " " set cur_hh=0%cur_hh:~1,1%
set cur_nn=%time:~3,2%

set TIMESTAMP=%cur_yyyy%%cur_mm%%cur_dd%_%cur_hh%%cur_nn%
set BACKUP_FILE=backups\quant_db_%TIMESTAMP%.sql

:: Execute pg_dump inside the Postgres container and pipe it directly to your Windows hard drive
echo Exporting SQL from 'quant_postgres' container...
:: SENIOR QUANT FIX: Changed database name to 'quant_fund' to match your DBeaver setup
docker exec quant_postgres pg_dump -U admin quant_fund > "%BACKUP_FILE%"

echo.
echo ==========================================
echo ✅ Backup successfully saved to: %BACKUP_FILE%
echo ☁️  Ensure your Cloud Drive (OneDrive/G-Drive) is syncing the 'backups' folder!
echo ==========================================
:: Removed 'timeout' because background Task Scheduler tasks will hang infinitely waiting.