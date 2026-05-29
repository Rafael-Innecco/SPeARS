#!/usr/bin/env bash
# Fetch the PA-100K dataset into classificacao/pa100k/data/
# so load_pa100k("pa100k/") finds the parquet files at pa100k/data/*.parquet.
set -euo pipefail

# Run relative to this script's directory regardless of where it was invoked.
cd "$(dirname "$0")"

if [ -d "data" ]; then
  echo "data/ already exists — nothing to do. Remove it to re-fetch."
  exit 0
fi

# git-xet is required to pull the LFS-tracked parquet files from Hugging Face.
curl -sSfL https://hf.co/git-xet/install.sh | sh

# Clone shallow into a temp dir, then move just the data/ folder here.
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

git clone --depth 1 https://huggingface.co/datasets/tuandunghcmut/PA-100K "$TMP"
mv "$TMP/data" ./data

echo "PA-100K ready at $(pwd)/data"
