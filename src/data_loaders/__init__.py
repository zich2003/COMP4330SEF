from .loader_orcl import loader_orcl
from .loader_adv import loader_adv
import copy

def build_dataloaders(cfg):
    
    supported_dataset = ['chest_xray', 'chexpert', 'chexpert_pneumonia']
    
    cfg = copy.deepcopy(cfg)
    
    dataset_name = cfg.get('name', '')
    
    if dataset_name in supported_dataset:
        return loader_orcl(cfg)
    
    elif dataset_name == 'adv':
        return loader_adv(cfg)
    
    else:
        raise ValueError(
            f'Unsupport dataset {dataset_name}'
        )