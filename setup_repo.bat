@echo off
REM ============================================================
REM setup_repo.bat
REM Sets up the branch structure for sawit-drone-sim on GitHub.
REM Run from the root folder of the repo.
REM ============================================================

echo.
echo === SAWIT DRONE SIM - REPO SETUP ===
echo.
echo Before continuing, make sure you have:
echo  1. Created a new empty GitHub repo (no README)
echo  2. The UE project folders for env1.0 and env2.0 ready locally
echo.
pause

REM Step 1: Init main branch (scripts + config)
echo.
echo [1/4] Initializing main branch...
git init
git checkout -b main
git add .
git commit -m "init: airsim scripts, config, and documentation"

REM Step 2: Add remote
echo.
set /p REMOTE="Enter your GitHub repo URL (https://github.com/username/repo.git): "
git remote add origin %REMOTE%

REM Step 3: Push main
echo.
echo [2/4] Pushing main branch...
git push -u origin main

REM Step 4: Branch env1.0
echo.
echo [3/4] Setting up branch env1.0...
echo Copy env_sawit_test.uproject + Content/ into the working directory when prompted.
pause
git checkout -b env1.0
echo # Environment 1.0 - Static Objects > README_ENV.md
echo UE4.27 project with static objects. See the main branch for scripts and installation instructions. >> README_ENV.md
git add README_ENV.md
git commit -m "env1.0: init static environment branch"
git push -u origin env1.0

REM Step 5: Branch env2.0
echo.
echo [4/4] Setting up branch env2.0...
git checkout -b env2.0
echo # Environment 2.0 - Dynamic Objects > README_ENV.md
echo UE4.27 project with dynamic objects. See the main branch for scripts and installation instructions. >> README_ENV.md
git add README_ENV.md
git commit -m "env2.0: init dynamic environment branch"
git push -u origin env2.0

echo.
echo ============================================================
echo Done! Branch structure:
echo   main   -^> scripts, config, docs
echo   env1.0 -^> UE project with static objects
echo   env2.0 -^> UE project with dynamic objects
echo ============================================================
echo.
git checkout main
echo Switched back to main.
