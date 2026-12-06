EPOCHS="${EPOCHS:-5}"
MODEL="DenseNet" # DenseNet
EXPT="BN"

python src/main.py \
    --dataset 'adv' \
    --model "${MODEL}" \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer "bn" \
    --epochs 5 \
    --expt "${MODEL}_tta_bn" \
    --pretrained_path "./checkpoints/${MODEL}/weights/${MODEL}_sur_only.pth"

python src/main.py \
    --dataset 'adv' \
    --model "${MODEL}" \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer "bn" \
    --epochs 5 \
    --expt "${EXPT}_DANN_${MODEL}" \
    --pretrained_path "./checkpoints/${MODEL}/weights/${MODEL}_dann.pth"
