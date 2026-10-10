from .masked_loss import MaskedBCEWithLogitsLoss
import torch.nn as nn

CUSTOM_CRITERISONS = {
    'MaskedBCEWithLogitsLoss': MaskedBCEWithLogitsLoss
}

def build_criterion(cfg: dict):
    
    criterion_name = cfg.get('name', 'MaskedBCEWithLogitsLoss')
    criterion = None
    criterion_params = cfg.get('params', {})
    
    if criterion_name in CUSTOM_CRITERISONS:
        criterion = CUSTOM_CRITERISONS[criterion_name]
    
    elif hasattr(nn, criterion_name):
        criterion = getattr(nn, criterion_name)
    
    else:
        raise ValueError(f"Unsupported loss function: '{criterion_name}'")

    return criterion(**criterion_params)