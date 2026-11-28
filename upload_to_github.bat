@echo off
REM Uploads the code in this folder to https://github.com/bukshitest/trustadaptiv
REM Requires Git for Windows (https://git-scm.com). Run by double-click from inside this folder.
REM Data files (*.xlsx, *.xls, *.pkl, *.csv, *.json) are excluded by .gitignore and are never uploaded.
cd /d "%~dp0"
if not exist .git (
  git init
  git branch -M main
  git remote add origin https://github.com/bukshitest/trustadaptiv.git
)
git pull origin main --allow-unrelated-histories --no-edit -X ours
git add -A
git status --short
git commit -m "Revision: corrected Q-learning initialization, bandit baselines, ablation, robustness analyses"
git push -u origin main
pause
