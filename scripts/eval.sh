echo "===> Evaluating Target Domain Supervised Model (Generalization Upper Bond)... <==="

python src/eval.py \
    --dataset 'chest_xray' \
    --model 'convnext' \
    --pretrained_path './checkpoints/output_weights/ConVNeXt_target_only.pth' \

echo "===> Evaluating Source Domain Supervised Model (CHECKING Overfit)... <==="

python src/eval.py \
    --dataset 'chexpert_pneumonia' \
    --model 'convnext' \
    --pretrained_path './checkpoints/output_weights/ConVNeXt_sur_only_finetuned.pth' \

echo "===> Evaluating Source Domain Supervised Model (Domain Gap)... <==="

python src/eval.py \
    --dataset 'chest_xray' \
    --model 'convnext' \
    --pretrained_path './checkpoints/output_weights/ConVNeXt_sur_only_finetuned.pth' \