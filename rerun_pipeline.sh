#!/usr/bin/env bash
set -euo pipefail

echo "=== Step 0: Checking project structure ==="
if [ ! -d "scripts" ] || [ ! -d "data" ]; then
  echo "Error: Please run this script from the svg-scaling-project root directory."
  exit 1
fi

echo "=== Step 1: Removing old fonts train raw file if it exists ==="
TARGET_FILE="data/raw/svg_fonts_simple_train.jsonl"
if [ -f "$TARGET_FILE" ]; then
  rm "$TARGET_FILE"
  echo "Removed $TARGET_FILE"
else
  echo "File not found, skipping: $TARGET_FILE"
fi

echo "=== Step 2: Downloading data ==="
python scripts/download_data.py

echo "=== Step 3: Cleaning SVGs ==="
python scripts/clean_svg.py

echo "=== Step 4: Training tokenizer ==="
python scripts/train_tokenizer.py

echo "=== Step 5: Computing dataset stats ==="
python scripts/dataset_stats.py

echo "=== Done ==="