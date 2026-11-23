python src/main.py \
    --dataset adv \
    --model resnet \
    --critersion MaskedBCEWithLogitsLoss \
    --trainer tent \
    --epochs 1 \
    --pretrained_path ./checkpoints/ResNet/weights/ResNet_sur_only.pth

python src/main.py \
    --dataset adv \
    --model densenet \
    --critersion MaskedBCEWithLogitsLoss \
    --trainer tent \
    --epochs 1 \
    --pretrained_path ./checkpoints/DenseNet/weights/DenseNet_sur_only.pth