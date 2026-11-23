
from .trainer_orcl import OracleTrainer
from .trainer_bn import BNTrainer
from .trainer_adv import ADVTrainer

from .eata import EATATrainer
from .tent import TENTTrainer

def build_trainer(model, criterion, optimizer, scheduler, cfg):
    """
    根据配置文件动态构建并实例化 Trainer 对象
    """
    name = cfg.get('name', 'oracle')

    match name:
        case 'oracle':
            
            return OracleTrainer(
                model=model,
                criterion=criterion,
                scheduler = scheduler,
                optimizer=optimizer,
            )
        
        case 'adversial':
                    
            return ADVTrainer(
                model=model,
                criterion=criterion,
                scheduler = scheduler,
                optimizer=optimizer
            )
            
        case 'bn':
            return BNTrainer(
                model=model
            )
        
        case 'eata':
            return EATATrainer(model=model)

        case 'tent':
            return TENTTrainer(model=model)

        
        case _:
            raise ValueError(f'Unsupported Trainer: {name}')