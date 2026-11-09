
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNet(nn.Module):

    def __init__(self, num_classes):

        super(ResNet, self).__init__()

        # Load pretrained ResNet-18
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)

        # Remove the original classification layer
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        # Feature extractor
        self.feature_extractor = backbone

        # New classification head
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):

        features = self.feature_extractor(x)
        logits = self.classifier(features)

        return features, logits
