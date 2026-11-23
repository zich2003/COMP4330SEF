python src/main.py \
    --dataset 'chexpert_pneumonia' \
    --model 'convnext' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer "oracle" \
    --epochs 5 \
    --num_classes 1 \
    --pos-weights 0.34 \


python src/main.py \
    --dataset 'chexpert_pneumonia' \
    --model 'resnet' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer "oracle" \
    --epochs 5 \
    --num_classes 1 \
    --pos-weights 0.34 \



python src/main.py \
    --dataset 'chexpert_pneumonia' \
    --model 'densenet' \
    --critersion 'MaskedBCEWithLogitsLoss' \
    --trainer "oracle" \
    --epochs 5 \
    --num_classes 1 \
    --expt 'sur_only'\
    --pos-weights 0.34 \

