EPOCHS="${EPOCHS:-5}"
MODEL="ResNet"
EXPT="BN"

python src/main.py \
    --dataset 'adv' \
    --model "${MODEL}" \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer "bn" \
    --epochs 5 \
    --expt "${MODEL}_tta_bn" \
    --pretrained_path "./checkpoints/${MODEL}/weights/${MODEL}_sur_only.pth"
