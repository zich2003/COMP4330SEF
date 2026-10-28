set -e
echo "===> Runing Convnext Source Target Experiment... <==="

python src/main.py \
    --dataset 'chexpert_pneumonia' \
    --model 'convnext' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer 'Fully_Supervised_Trainer' \
    --epochs 30 \
    --pretrained_path './checkpoints/output_weights/ConVNeXt_sur_only_pretrained.pth' \
    --num_classes 1 \