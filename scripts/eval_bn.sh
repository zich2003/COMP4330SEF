set -e

MODEL="ResNet"
EXPT="bn"


echo "===> Evaluating BN Model... <==="

python src/eval.py \
    --dataset chest_xray \
    --model "${MODEL}" \
    --pretrained_path "./checkpoints/${MODEL}/weights/bn_adapted_model.pth" \
    --experiment_name "${MODEL}_${EXPY}" \