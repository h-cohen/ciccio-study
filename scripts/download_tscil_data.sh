#!/usr/bin/env bash
# Fetch the official TSCIL processed data (Qiao et al., KDD 2024).
# Source folder: https://drive.google.com/drive/folders/1EFdD07myqmqHhRsjeQ83MdF8gHZXDWLR
# The folder also contains unrelated datasets (e.g. mmfi); only the five below are needed.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
mkdir -p data/raw/zips data/processed

ids=(
  "146JrCv7NqW1s3818Tbuq8hTEcqviXlqY HAR_inertial.zip"
  "1x6s83JKkYqeWeV7M8GAI-Isn8C9YeSZE UWave.zip"
  "1bgs6YwpN4EgL5X-fbtQ06lsVbkHaer8r DailySports.zip"
  "1GVy7JQDfCUlk-aI-E5I7HVCjQKFaCdm3 WISDM.zip"
  "1w0mDXTOy_Xj4XBHFn_GyKQCb0frdG5Wr GRABMyo.zip"
)
for pair in "${ids[@]}"; do
  set -- $pair
  uvx gdown --continue -O "data/raw/zips/$2" "https://drive.google.com/uc?id=$1"
  unzip -q -o "data/raw/zips/$2" -d data/processed
done

# The benchmark reads ./data/saved relative to its working directory.
mkdir -p data/saved
for d in HAR_inertial UWave DailySports WISDM GRABMyo; do
  ln -sfn "../processed/$d" "data/saved/$d"
done
echo "done: $(ls data/processed)"
