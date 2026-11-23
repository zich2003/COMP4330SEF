from turtle import color

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load prediction results

model = 'ResNet'

files = {
    "Pretrained": f"./checkpoints/{model}/analyze/source_only_target_test.csv",
    "No Pretrained": f"./checkpoints/{model}/analyze/{model}_No_pretrained.csv",
    "DANN": f"./checkpoints/{model}/analyze/{model}_DANN.csv",
    "DANN_TTA": f"./checkpoints/{model}/analyze/{model}_BN.csv",
} 

data = {}

for name, path in files.items():
    df = pd.read_csv(path)
    data[name] = (
        df["prob"].to_numpy(),
        df["labels"].to_numpy().astype(int)
    )

# =====================================
# 1. Recall vs. Classification Threshold
# =====================================

thresholds = np.linspace(0, 1, 201)

fig, ax = plt.subplots(figsize=(7, 5))

for name, (probs, labels) in data.items():
    positive = labels == 1
    recall = [
        np.sum((probs >= t) & positive) / np.sum(positive)
        for t in thresholds
    ]

    ax.plot(thresholds, recall, label=name, linewidth=2)

ax.set_xlabel("Classification Threshold")
ax.set_ylabel("Recall")
ax.set_title("Recall vs. Classification Threshold")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(f"./checkpoints/{model}/analyze/img/recall_threshold.png", dpi=300)
plt.show()


# =====================================
# 2. Bidirectional Probability Histogram
# =====================================

bins = np.linspace(0, 1, 31)

fig, axes = plt.subplots(1, 4, figsize=(15, 5), sharex=True)

# Use a common y-axis scale
max_height = 0

for probs, labels in data.values():
    for cls in [0, 1]:
        values = probs[labels == cls]
        if len(values):
            counts, _ = np.histogram(
                values, bins=bins,
                weights=np.ones(len(values)) / len(values)
            )
            max_height = max(max_height, counts.max())

for ax, (name, (probs, labels)) in zip(axes, data.items()):

    positive = probs[labels == 1]
    negative = probs[labels == 0]

    # Positive samples: upward
    ax.hist(
        positive,
        bins=bins,
        weights=np.ones(len(positive)) / len(positive),
        alpha=0.7,
        label="Positive (1)",
        color='red'
    )

    # Negative samples: downward
    ax.hist(
        negative,
        bins=bins,
        weights=-np.ones(len(negative)) / len(negative),
        alpha=0.7,
        label="Negative (0)"
    )

    ax.axhline(0, linewidth=0.8, color="black")

    ax.set_title(name)
    ax.set_xlabel("Predicted Probability")
    ax.set_xlim(0, 1)
    ax.set_ylim(-max_height * 1.15, max_height * 1.15)
    ax.grid(alpha=0.2)
    ax.legend()

axes[0].set_ylabel("Fraction of Samples per Bin")

fig.suptitle("Predicted Probability Distribution", fontsize=14)
plt.tight_layout()
plt.savefig(f"./checkpoints/{model}/analyze/img//probability_distribution.png", dpi=300)
plt.show()