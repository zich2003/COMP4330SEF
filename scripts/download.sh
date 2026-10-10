#!/bin/bash
set -e

DATA_DIR='./data'

CHEXPERT_DATA_DIR="./data/CheXpert-v1.0-small"

CHEXPERT_DATASET="ashery/chexpert"
GUANGZHOU_DATASET="tolgadincer/labeled-chest-xray-images"  # 或 paultimothymooney/chest-xray-pneumonia

mkdir -p "$DATA_DIR"

echo "===> Downloading CheXpert dataset... <==="
kaggle datasets download -d "$CHEXPERT_DATASET" -p "$CHEXPERT_DATA_DIR" --unzip
echo "===> CheXpert Download finished <====="

echo "===> Downloading Guangzhou Pediatric Chest X-ray dataset... <==="
kaggle datasets download -d "$GUANGZHOU_DATASET" -p "$DATA_DIR" --unzip
echo "===> Guangzhou Download finished <====="