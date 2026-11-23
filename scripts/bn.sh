python src/main.py \
    --dataset 'adv' \
    --model 'resnet' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer 'bn' \
    --epochs 5 \
    --expt 'dann_tta_bn' \
    --pretrained_path './checkpoints/ResNet/weights/ResNet_dann.pth'
