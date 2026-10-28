import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight=None, **kwargs):
        super().__init__()
        
        if pos_weight is not None:
            print('POS_WEIGHT found...')
            if not isinstance(pos_weight, torch.Tensor):
                pos_weight = torch.tensor(pos_weight, dtype=torch.float)

            if pos_weight.numel() == 1:
                pos_weight = pos_weight.view(-1)[0]  # 取出标量值
            
            self.register_buffer('pos_weight', pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits, labels, mask=None):

        logits = logits.view(-1)
        labels = labels.view(-1)
        
        pw = getattr(self, 'pos_weight', None)
        
        loss_matrix = F.binary_cross_entropy_with_logits(
            logits, 
            labels, 
            pos_weight=pw, 
            reduction='none'
        )
        

        if mask is not None:
            mask = mask.view(-1)
            loss_matrix = loss_matrix * mask
            return loss_matrix.sum() / (mask.sum() + 1e-8)
        
        return loss_matrix.mean()