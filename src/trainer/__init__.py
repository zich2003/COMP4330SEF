
from .trainer_orcl import OracleTrainer
from .trainer_bn import BNTrainer
from .trainer_adv import ADVTrainer

from .trainer_eata import EATATrainer
from .trainer_tent import TENTTrainer

def build_trainer(model, criterion, optimizer, scheduler, cfg):
    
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