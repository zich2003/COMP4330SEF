set -e
echo "===> Runing Convnext Target Only Experiment... <==="

python src/main.py
    --dataset 'chest_xray' \ 
    --model 'convnext' \
    --critersion 'MaskedBCEWithLogitsLoss' \ 
    --trainer 'Fully_Supervised_Trainer' \ 
    --epochs 30 \