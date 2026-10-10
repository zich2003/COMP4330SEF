import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched


def build_scheduler(optimizer: optim.Optimizer, cfg: dict):
    
    """
    Dynamically build a PyTorch learning rate scheduler based on a configuration dictionary.
    """
    
    lr_sched_name = cfg.get('name')
    params = cfg.get('params', {})
    cfg.pop('name',{})
    
    if hasattr(lr_sched, lr_sched_name):
        lr_sched_cls = getattr(lr_sched, lr_sched_name)
    else:
        raise ValueError(
            f'Unsupported scheduler {lr_sched_name}'
        )
    
    scheduler = lr_sched_cls(optimizer, **params)
    
    return scheduler