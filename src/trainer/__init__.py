
from .fully_supervised_trainer import FullySupervisedTrainer


def build_trainer(model, criterion, optimizer, scheduler, cfg):
    """
    根据配置文件动态构建并实例化 Trainer 对象
    """
    name = cfg.get('name', 'FullySupervisedTrainer')

    match name:
        case 'fully_supervised_trainer':
            
            return FullySupervisedTrainer(
                model=model,
                criterion=criterion,
                scheduler = scheduler,
                optimizer=optimizer,
            )
        case _:
            raise ValueError(f'Unsupported Trainer in src.trainer: {name}')