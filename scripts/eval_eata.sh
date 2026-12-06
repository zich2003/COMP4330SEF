EPOCHS="${EPOCHS:-5}"
MODEL="DenseNet" # ResNet
EXPT="EATA"

python src/eval.py \
    --dataset chest_xray \
    --model "${MODEL}" \
    --pretrained_path "./checkpoints/${MODEL}/weights/${EXPT}_${MODEL}.pth" \
    --experiment_name "${MODEL}_eata" \