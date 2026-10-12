from .split_chest import split_chest
import yaml
import copy

def split_dataset(cfg:dict):

    dataset_name = cfg.get('name')
    
    match dataset_name:
        case 'chest_xray':
            return split_chest(root_dir = cfg.get('root_dir'), random_seed=cfg.get('random_seed'))
        
        case _:
            raise ValueError(
                f'Unsupported Dataset: {dataset_name}'
            )
    