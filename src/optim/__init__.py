import torch.nn as nn
import torch.optim as optim

CUSTOM_OPTIMIZERS = {}  

def build_optimizer(model: nn.Module, cfg: dict) -> optim.Optimizer:

    """
    Build and instantiate an optimizer based on configuration.
    """

    opt_name = cfg.get('name')
    opt_params = cfg.get('params', {}).copy()  
    
    if opt_name in CUSTOM_OPTIMIZERS:
        optim_cls = CUSTOM_OPTIMIZERS[opt_name]
        
    elif hasattr(optim, opt_name):
        optim_cls = getattr(optim, opt_name)
        
    else:
        raise ValueError(f"Unsupported Optimizer: '{opt_name}'")

    base_lr = opt_params.pop('lr', 1e-3)
    backbone_lr = cfg.get('backbone_lr', base_lr * 0.1)

    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        
        if not param.requires_grad:
            continue
        
        if 'backbone' in name or 'features' in name:
            backbone_params.append(param)
            
        else:
            head_params.append(param)

    param_groups = []
    
    if backbone_params:
        param_groups.append({'params': backbone_params, 'lr': backbone_lr})
        
    if head_params:
        param_groups.append({'params': head_params, 'lr': base_lr})

    if not param_groups:
        raise ValueError("No trainable parameters found in the model!")
    
    return optim_cls(param_groups, **opt_params)