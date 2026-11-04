import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBCEWithLogitsLoss(nn.Module):

    def __init__(self, pos_weights=None):
        super().__init__()

        if pos_weights is not None:
            pos_weights = torch.as_tensor(
                pos_weights, dtype=torch.float32
            )

        self.register_buffer("pos_weights", pos_weights)

    def forward(self, logits, labels, mask=None):

        logits = logits.float()
        labels = labels.to(device=logits.device, dtype=torch.float32)

        # Automatically ignore NaN and -1
        valid_mask = torch.isfinite(labels) & (labels != -1)

        if mask is not None:
            valid_mask &= mask.to(logits.device).bool()

        if not valid_mask.any():
            return logits[valid_mask].sum()

        # Replace invalid values before BCE
        safe_logits = torch.where(
            valid_mask, logits, torch.zeros_like(logits)
        )

        safe_labels = torch.where(
            valid_mask, labels, torch.zeros_like(labels)
        )

        loss_matrix = F.binary_cross_entropy_with_logits(
            safe_logits,
            safe_labels,
            pos_weight=self.pos_weights,
            reduction="none"
        )

        return loss_matrix.masked_select(valid_mask).mean()