#!/usr/bin/env bash
set -e
echo "[1/3] Installing requirements..."
pip install -r requirements.txt
echo "[2/3] Downloading 50 demo images..."
python prepare_dataset.py
echo "[3/3] Building indexes..."
python build_index.py
echo "Done. Start UI with: streamlit run app.py"
