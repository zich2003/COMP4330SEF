from .split_chest import split_chest_data
import yaml
import copy

def split_dataset(cfg:dict):
    with open('./configs/dataset_config.yaml', 'a+') as f:
        dataset_cfg = yaml.safe_load(f)
    
    dataset_cfg = copy.deepcopy(dataset_cfg)
    
    dataset_name = cfg.get('name')
    
    match dataset_name:
        case 'chest_xray':
            return split_chest_data(root_dir = cfg.get('root_dir'))
        case _:
            raise ValueError(
                f'Unsupported Dataset: {dataset_name}'
            )
    