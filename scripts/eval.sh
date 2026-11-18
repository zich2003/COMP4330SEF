echo "===> Evaluating Target Domain Supervised Model (Generalization Upper Bond)... <==="

python src/eval.py \
    --dataset 'chest_xray' \
    --model 'densenet' \
    --pretrained_path './checkpoints/DenseNet/weights/DenseNet_tgt_only.pth' \
    --experiment_name 'oracle_target_test'

echo "===> Evaluating Source Domain Supervised Model (CHECKING Overfit)... <==="

python src/eval.py \
    --dataset 'chexpert_pneumonia' \
    --model 'densenet' \
    --pretrained_path './checkpoints/DenseNet/weights/DenseNet_sur_only.pth' \
    --experiment_name 'source_only_source_test'

echo "===> Evaluating Source Domain Supervised Model (Domain Gap)... <==="

python src/eval.py \
    --dataset 'chest_xray' \
    --model 'densenet' \
    --pretrained_path './checkpoints/DenseNet/weights/DenseNet_sur_only.pth' \
    --experiment_name 'source_only_target_test'

echo "===> Evaluating Target Domain Supervised Model in Source test (Domain Gap)... <==="

python src/eval.py \
    --dataset 'chexpert_pneumonia' \
    --model 'densenet' \
    --pretrained_path './checkpoints/DenseNet/weights/DenseNet_tgt_only.pth' \
    --experiment_name 'target_only_source_test'
