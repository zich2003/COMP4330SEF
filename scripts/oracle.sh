set -e
echo "===> Runing Convnext Target Only Experiment... <==="


python src/main.py \
    --dataset 'chest_xray' \
    --model 'convnext' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer 'oracle' \
    --epochs 5 \
    --expt 'tgt_only' \
    --pos-weights 0.34



python src/main.py \
    --dataset 'chexpert' \
    --model 'convnext' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --pos-weights 0.0986 0.0511 0.1385 0.9689 0.0388 0.3476 0.0728 0.0257 0.1857 0.1023 0.6669 0.0132 0.0403 \
    --trainer "oracle" \
    --epochs 5 \
    --num_classes 13 \
    --expt 'sur_only_pretrained'


set -e
echo "===> Runing Convnext Source Only Experiment... <==="

python src/main.py \
    --dataset 'chexpert_pneumonia' \
    --model 'convnext' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer "oracle" \
    --epochs 5 \
    --pretrained_path './checkpoints/output_weights/ConVNeXt_sur_only_pretrained.pth' \
    --num_classes 1 \
    --expt 'sur_only'\
    --pos-weights 0.34

