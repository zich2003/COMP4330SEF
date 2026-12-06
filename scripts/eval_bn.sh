set -e

MODEL="DenseNet"
EXPT="bn"


echo "===> Evaluating BN Model... <==="

python src/eval.py \
    --dataset chest_xray \
    --model "${MODEL}" \
    --pretrained_path "./checkpoints/${MODEL}/weights/${MODEL}_tta_bn.pth" \
    --experiment_name "${MODEL}_${EXPY}" \

python src/eval.py \
    --dataset chest_xray \
    --model "${MODEL}" \
    --pretrained_path "./checkpoints/${MODEL}/weights/DANN_BN_${Model}.pth" \
    --experiment_name "${MODEL}_${EXPT}_DANN" \