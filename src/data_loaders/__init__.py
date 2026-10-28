from .dataloader import load
import copy

def build_dataloaders(cfg):
    
    supported_dataset = ['chest_xray', 'chexpert', 'chexpert_pneumonia']
    
    cfg = copy.deepcopy(cfg)
    
    dataset_name = cfg.get('name')
    
    if dataset_name in supported_dataset:
        return load(cfg)
    else:
        raise ValueError(
            f'Unsupport dataset {dataset_name}'
        )