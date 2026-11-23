set -e

echo "===> Evaluating BN Model... <==="

python src/eval.py \
    --dataset chest_xray \
    --model resnet \
    --pretrained_path ./checkpoints/ResNet/weights/ResNet_dann.pth \
    --experiment_name ResNet_DANN \