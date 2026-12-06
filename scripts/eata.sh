EPOCHS="${EPOCHS:-5}"
MODEL="DenseNet" # ResNet
EXPT="EATA"


echo "===> Training EATA (No UDA)... <==="

python src/main.py \
    --dataset 'adv' \
    --model "${MODEL}" \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer 'eata' \
    --epochs 1 \
    --expt "${EXPT}_${MODEL}" \
    --pretrained_path "./checkpoints/${MODEL}/weights/${MODEL}_sur_only.pth"
