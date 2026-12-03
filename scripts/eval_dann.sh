set -e

echo "===> Evaluating BN Model... <==="

python src/eval.py \
    --dataset chest_xray \
    --model densenet \
    --pretrained_path ./checkpoints/DenseNet/weights/DenseNet_dann.pth \
    --experiment_name DenseNet_DANN \