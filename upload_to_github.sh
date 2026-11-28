#!/bin/sh
# Uploads the code in this folder to https://github.com/bukshitest/trustadaptiv (Linux/macOS, requires git).
# Data files (*.xlsx, *.xls, *.pkl, *.csv, *.json) are excluded by .gitignore and are never uploaded.
set -e
cd "$(dirname "$0")"
if [ ! -d .git ]; then
  git init
  git branch -M main
  git remote add origin https://github.com/bukshitest/trustadaptiv.git
fi
git pull origin main --allow-unrelated-histories --no-edit -X ours || true
git add -A
git status --short
git commit -m "Revision: corrected Q-learning initialization, bandit baselines, ablation, robustness analyses"
git push -u origin main
