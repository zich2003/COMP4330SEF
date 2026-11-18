import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    accuracy_score
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 1. Define D-Classifier
class DomainClassifier(nn.Module):
    def __init__(self, input_dim, hidden_size=64):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),

            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        return self.mlp(x)
    

# 2. Extract features
def extract_features(model, loader, model_name):

    features = []

    model.eval()

    with torch.no_grad():
        for images in loader:
            images = images.to(device)

            if model_name == "densenet121":
                x = model.features(images)
                x = torch.relu(x)
                x = nn.functional.adaptive_avg_pool2d(x, 1)
                x = torch.flatten(x, 1)

            elif model_name == "convnext_tiny":
                x = model.features(images)
                x = model.avgpool(x)
                x = torch.flatten(x, 1)

            features.append(x.cpu())

    return torch.cat(features, dim=0)


# 3. Load trained D-Classifier
input_dim = 768  # DenseNet121: 1024; ConvNeXt-Tiny: 768

d_classifier = DomainClassifier(input_dim).to(device)

d_classifier.load_state_dict(
    torch.load("d_classifier.pth", map_location=device)
)

d_classifier.eval()


# 4. Extract Adult and Pediatric features
adult_features = extract_features(
    backbone, adult_loader, "densenet121"
)

pediatric_features = extract_features(
    backbone, pediatric_loader, "densenet121"
)


# 5. Balance domain sample numbers
n = min(len(adult_features), len(pediatric_features))

adult_features = adult_features[:n]
pediatric_features = pediatric_features[:n]


# 6. Combine features
X = torch.cat(
    [adult_features, pediatric_features],
    dim=0
).to(device)

# 0 = Adult, 1 = Pediatric
y = np.concatenate([
    np.zeros(n),
    np.ones(n)
])


# 7. Domain prediction
with torch.no_grad():
    logits = d_classifier(X).squeeze(1)
    probabilities = torch.sigmoid(logits).cpu().numpy()

predictions = (probabilities >= 0.5).astype(int)


# 8. Evaluation
print("Accuracy:", accuracy_score(y, predictions))
print("Balanced Accuracy:", balanced_accuracy_score(y, predictions))
print("ROC-AUC:", roc_auc_score(y, probabilities))