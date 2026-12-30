@echo off
title FraudGuard
cd /d "%~dp0"
echo.
echo  FraudGuard - demarrage
echo  ----------------------
docker info >nul 2>&1
if errorlevel 1 (
  echo  Docker Desktop n'est pas demarre.
  echo  Ouvrez Docker Desktop, attendez "Engine running", puis relancez ce fichier.
  echo  S'il n'est pas installe : https://www.docker.com/products/docker-desktop/
  pause
  exit /b 1
)
echo  Construction et lancement. La premiere fois, cela peut etre long.
docker compose up -d --build
if errorlevel 1 (
  echo.
  echo  Le lancement a echoue. Lisez le message ci-dessus.
  echo  "port is already allocated" : fermez l'autre version du projet, puis relancez.
  pause
  exit /b 1
)
docker compose exec -T api python scripts/seed_if_empty.py
start "" http://127.0.0.1:8501
echo.
echo  C'est pret : http://127.0.0.1:8501
echo  Pour arreter, double-cliquez sur ARRETER.bat
pause
