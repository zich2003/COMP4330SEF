set -e
echo "===> Runing Convnext Source Only Experiment... <==="

python src/main.py \
    --dataset 'chexpert' \
    --model 'convnext' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer 'Fully_Supervised_Trainer' \
    --epochs 30 \
    --num_classes 13