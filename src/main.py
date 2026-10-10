from models import build_model 
from easydict import EasyDict as edict
from losses import build_criterion
from optim import build_optimizer
from trainer import build_trainer
from schedular import build_scheduler
from data_loaders import build_dataloaders

import yaml

from datasets import split_dataset

def FullySupervisedTargetDomainExperiment(cfg):
    
    split_dataset(cfg=cfg.get('dataset'))
    data_loaders = build_dataloaders(cfg=cfg.get('data_loaders'))
    model = build_model(cfg=cfg.get('model'))
    
    criterion = build_criterion(cfg=cfg.get('criterion'))
    optimizer = build_optimizer(model=model, cfg=cfg.get('optimizer'))
    scheduler = build_scheduler(optimizer=optimizer, cfg=cfg.get('scheduler'))
    
    cfg_params = cfg.get('trainer').get('params')

    trainer = build_trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        cfg = cfg.get('trainer')
    )
    
    trainer.fit(data_loaders=data_loaders, cfg=cfg_params)

    
with open('./configs/convnext_target_only.yaml') as train_cfg:
    cfg = edict(yaml.safe_load(train_cfg))

with open('./configs/dataset_config.yaml') as dataset_cfg:
    cfg_dataset = edict(yaml.safe_load(dataset_cfg))

def main():
    cfg['dataset'] = cfg_dataset.get('chest_xray')
    return FullySupervisedTargetDomainExperiment(cfg=cfg)

if __name__ == '__main__':
    main()