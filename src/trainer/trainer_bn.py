
import copy
import os
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    recall_score,
    confusion_matrix
)


class BNTrainer:

    def __init__(
        self,
        model,
        device=None,
        threshold=0.5,
    ):

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.source_model = copy.deepcopy(model).to(self.device)
        self.model = copy.deepcopy(model).to(self.device)

        self.threshold = threshold

        self.save_dir = (
            f"./checkpoints/{self.model.__class__.__name__}/weights"
        )

        os.makedirs(self.save_dir, exist_ok=True)

    # ==================================================
    # 1. BN Adaptation
    # ==================================================

    def adapt(self, target_loader):

        self.model.eval()

        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False

        # Update BN running statistics only
        for module in self.model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.train()

        with torch.no_grad():

            for batch in target_loader:

                images = (
                    batch[0]
                    if isinstance(batch, (list, tuple))
                    else batch
                )

                images = images.to(self.device)

                self.model(images)

        self.model.eval()

        print("BN Adaptation completed.")


    def evaluate(self, model, loader, stage="Evaluation"):

        model.eval()

        all_labels = []
        all_probs = []

        with torch.no_grad():

            for images, labels in loader:

                images = images.to(self.device)

                outputs = model(images)

                if isinstance(outputs, (tuple, list)):
                    logits = outputs[-1]
                else:
                    logits = outputs

                # Single-logit or two-logit output
                if logits.shape[1] == 1:
                    probs = torch.sigmoid(logits).squeeze(1)
                else:
                    probs = torch.softmax(logits, dim=1)[:, 1]

                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().view(-1).numpy())

        predictions = (
            torch.tensor(all_probs).numpy() >= self.threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            all_labels,
            predictions,
            labels=[0, 1]
        ).ravel()

        specificity = (
            tn / (tn + fp) if (tn + fp) > 0 else 0
        )

        try:
            auc = roc_auc_score(all_labels, all_probs)
        except ValueError:
            auc = float("nan")

        metrics = {
            "Accuracy": accuracy_score(all_labels, predictions),
            "ROC-AUC": auc,
            "Recall": recall_score(
                all_labels,
                predictions,
                zero_division=0
            ),
            "Specificity": specificity
        }

        print(f"\n===== {stage} =====")

        for name, value in metrics.items():
            print(f"{name:<12}: {value:.4f}")

        return metrics, all_probs


    def save_model(self, filename="bn_adapted_model.pth"):

        save_path = os.path.join(
            self.save_dir,
            filename
        )

        torch.save(self.model.state_dict(), save_path)

        print(f"Model saved to: {save_path}")

        return save_path

    def fit(
        self,
        data_loaders,
        cfg,
        save=True,
    ):

        tgt_train_loader = data_loaders['train']['tgt']
        tgt_val_loader = data_loaders['val']['tgt']

        # Load pretrained Source Model
        state_dict = torch.load(
            cfg.get('pretrained_path'),
            map_location=self.device,
            weights_only=True
        )

        # Load the same weights into both models
        self.source_model.load_state_dict(
            state_dict,
            strict=True
        )

        self.model.load_state_dict(
            state_dict,
            strict=True
        )

        # Before adaptation
        before_metrics, before_probs = self.evaluate(
            self.source_model,
            tgt_val_loader,
            stage="Before BN Adaptation"
        )

        # Adapt using unlabeled target data
        self.adapt(
            target_loader=tgt_train_loader
        )

        # After adaptation
        after_metrics, after_probs = self.evaluate(
            self.model,
            tgt_val_loader,
            stage="After BN Adaptation"
        )

        # Save adapted model
        save_path = None

        if save:
            save_path = self.save_model()

        return {
            "before": before_metrics,
            "after": after_metrics,
            "before_probs": before_probs,
            "after_probs": after_probs,
            "model": self.model,
            "save_path": save_path
        }
