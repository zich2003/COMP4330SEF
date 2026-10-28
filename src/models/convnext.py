import torch.nn as nn
from torchvision.models import convnext_tiny
import torch

class ConVNeXt(nn.Module):
    def __init__(self, num_classes, stochastic_depth_prob):

        super(ConVNeXt, self).__init__()
        
        self.drop_path_rate = stochastic_depth_prob
        
        backbone = convnext_tiny(weights='DEFAULT', stochastic_depth_prob = stochastic_depth_prob)
        
        in_features = backbone.classifier[2].in_features
        backbone.classifier[2] = nn.Identity()

        self.feature_extractor = backbone
        self.classifier = nn.Linear(in_features, num_classes)
        

    def forward(self, x):
        features = self.feature_extractor(x)
        logists = self.classifier(features)
        return features, logists
