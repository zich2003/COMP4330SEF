import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedBCEWithLogitsLoss(nn.Module):
    """
    Masked Binary Cross-Entropy with Logits Loss.
    Designed for multi-label molecular toxicity prediction tasks (e.g., Tox21)
    containing missing labels represented as NaN values.
    """
    
    def __init__(self, reduction: str = 'mean', pos_weight: list = None):
        super().__init__()
        self.reduction = reduction
        
        if pos_weight is not None:
            if not isinstance(pos_weight, torch.Tensor):
                pos_weight = torch.tensor(pos_weight, dtype=torch.float)
                
            self.register_buffer('pos_weight', pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for computing the masked binary cross-entropy loss.
        """

        mask = ~torch.isnan(targets)
        
        targets_clean = torch.nan_to_num(targets, nan=0.0)
        
        loss_matrix = F.binary_cross_entropy_with_logits(
            logits, 
            targets_clean, 
            pos_weight=self.pos_weight, 
            reduction='none'
        )
        
        masked_loss = loss_matrix * mask.float()
        

        if self.reduction == 'mean':
            return masked_loss.sum() / mask.sum().clamp(min=1.0)
        
        elif self.reduction == 'sum':
            return masked_loss.sum()
        else:
            return masked_loss