set -e

echo "===> Evaluating BN Model... <==="

python src/eval.py \
    --dataset chest_xray \
    --model resnet \
    --pretrained_path ./checkpoints/ResNet/weights/bn_adapted_model.pth \
    --experiment_name ResNet_BN \