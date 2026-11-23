from .convnext import ConVNeXt
from .resnet import ResNet
from .densenet import DenseNet

import copy

def build_model(cfg:dict):
    cfg = copy.deepcopy(cfg)
    
    model_name:str = cfg.get('name') or 'resnet'
    
    model_name = model_name.lower()
    
    model_config = cfg.get('model_cfg')
    
    match model_name:
        
        case 'convnext':
            return ConVNeXt(**model_config)
        
        case 'resnet':
            return ResNet(**model_config)
        
        case 'densenet':
            return DenseNet(**model_config)
        
        case _:
            raise ValueError(
                f'Unsupport Model: {model_name}'
            )