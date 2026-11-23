python src/eval.py \
    --dataset chest_xray \
    --model convnext \
    --pretrained_path ./checkpoints/ConVNeXt/weights/ConvNext_sur_only_no_pretrained.pth \
    --experiment_name ConvNext_No_pretrained \

python src/eval.py \
    --dataset chest_xray \
    --model densenet \
    --pretrained_path ./checkpoints/DenseNet/weights/DenseNet_sur_only_no_pretrained.pth  \
    --experiment_name DenseNet_No_pretrained \

python src/eval.py \
    --dataset chest_xray \
    --model resnet \
    --pretrained_path ./checkpoints/ResNet/weights/ResNet_sur_only_no_pretrained.pth \
    --experiment_name ResNet_No_pretrained \