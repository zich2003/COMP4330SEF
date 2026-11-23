"""沿用 eval.py 的命令參數與評估流程，載入使用 batch statistics 的 TENT 模型。"""
import torch.nn as nn

import eval as evaluation
from models import build_model


def build_tent_model(cfg):
    model = build_model(cfg)
    # 與 TENT 訓練一致，使用當前批次統計量，故權重檔沒有 running_mean/var。
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.track_running_stats = False
            layer.running_mean = None
            layer.running_var = None
    return model


if __name__ == '__main__':
    evaluation.build_model = build_tent_model
    evaluation.main()
