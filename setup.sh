#!/bin/bash
# One-time setup: bash setup.sh   (needs Telco-Customer-Churn.csv in this folder)
set -e
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
if ! command -v mysql >/dev/null 2>&1; then brew install mysql; fi
brew services start mysql || true
sleep 5
mysql -u root -e "CREATE DATABASE IF NOT EXISTS churn_db;"
python load_db.py
python train.py
echo "Done! Now run: streamlit run app.py"
