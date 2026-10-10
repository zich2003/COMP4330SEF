from .target_domain_dataloader import load_target
import copy

def build_dataloaders(cfg):
    
    cfg = copy.deepcopy(cfg)
    
    dataset_name = cfg.get('name')
    cfg.pop('name', {})
    
    match dataset_name:
        case 'chest_xray':
            return load_target(cfg)
        
        case _:
            raise ValueError(
                f'Unsupport dataset {dataset_name}'
            )