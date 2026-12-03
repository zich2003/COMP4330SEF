#!/usr/bin/env bash
set -e

EPOCHS="${EPOCHS:-15}"
MODEL="ConvNeXt"
EXPT="dann"

python src/main.py \
    --dataset 'adv' \
    --model "${MODEL}" \
    --epochs "${EPOCHS}" \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer 'adversial' \
    --expt "${EXPT}_${MODEL}" \
    --pretrained_path "./checkpoints/${MODEL}/weights/${MODEL}_sur_only.pth"