@echo off
title FraudGuard
cd /d "%~dp0"
docker compose down
echo  Projet arrete. Les paiements et les decisions sont conserves.
pause
