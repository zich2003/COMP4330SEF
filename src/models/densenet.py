import torch.nn as nn
from torchvision.models import DenseNet121_Weights, densenet121

class DenseNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        backbone = densenet121(weights=DenseNet121_Weights.DEFAULT)
        in_features = backbone.classifier.in_features
        backbone.classifier = nn.Identity()

        self.backbone = backbone
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return features, logits
