import torch
from torch.autograd import Function
import torch.nn as nn

class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


def DANNLoss(src_features, tgt_features, domain_classifier, coeff):
    
    rev_src_feat = ReverseLayerF.apply(src_features, coeff)
    rev_tgt_feat = ReverseLayerF.apply(tgt_features, coeff)
    
    domain_features = torch.cat([rev_src_feat, rev_tgt_feat], dim=0)
    domain_logits = domain_classifier(domain_features)
    
    batch_size = src_features.size(0)
    
    domain_labels = torch.cat([
        
        torch.zeros(batch_size, 1, device=src_features.device),
        torch.ones(batch_size, 1, device=src_features.device)
        
    ], dim=0)
    
    loss = nn.BCEWithLogitsLoss()(domain_logits, domain_labels)


    with torch.no_grad():
        preds = (torch.sigmoid(domain_logits) > 0.5).float()
        acc = (preds == domain_labels).float().mean().item()
        
    return loss, acc