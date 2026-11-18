python src/main.py \
    --dataset 'adv' \
    --model 'densenet' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer 'bn' \
    --epochs 5 \
    --expt 'tta_bn' \
    --pretrained_path './checkpoints/DenseNet/weights/DenseNet_sur_only.pth'
