#!/usr/bin/env bash
set -e

MODEL="ResNet"

python analyze/eval_source_pathologies.py \
    --model "${MODEL}" \
    --source-weights "./checkpoints/${MODEL}/weights/${MODEL}_sur_only.pth"
