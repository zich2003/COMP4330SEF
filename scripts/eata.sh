python src/main.py \
    --dataset 'adv' \
    --model 'resnet' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer 'eata' \
    --epochs 1 \
    --expt 'tta_eata' \
    --pretrained_path './checkpoints/ResNet/weights/ResNet_sur_only.pth'

python src/main.py \
    --dataset 'adv' \
    --model 'densenet' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer 'eata' \
    --epochs 1 \
    --expt 'tta_eata' \
    --pretrained_path './checkpoints/DenseNet/weights/DenseNet_sur_only.pth'
