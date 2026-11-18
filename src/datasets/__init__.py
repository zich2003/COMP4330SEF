from .split_chest import split_chest
from .split_chexpert import split_chexpert
from .split_pneumonia import split_pneumonia


def split_dataset(cfg:dict):

    dataset_name = cfg.get('name')
    
    match dataset_name:
        case 'chest_xray':
            return split_chest(cfg=cfg)
        
        case 'chexpert':
            return split_chexpert(cfg=cfg)
        
        case 'chexpert_pneumonia':
            return split_pneumonia(cfg=cfg)
        
        case 'adv':
            
            split_pneumonia(cfg=cfg)
            split_chest(cfg=cfg)
            
        case _:
            raise ValueError(
                f'Unsupported Dataset: {dataset_name}'
            )
    