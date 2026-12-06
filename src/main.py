from ast import Dict
from email.policy import default

from models import build_model 
from easydict import EasyDict as edict
from losses import build_criterion
from optim import build_optimizer
from trainer import build_trainer
from schedular import build_scheduler
from data_loaders import build_dataloaders
import pprint
import yaml

from datasets import split_dataset
import argparse

import torch
import ast

def run_supervised(cfg):
    
    
    # split_dataset(cfg=cfg.get('dataset'))
    
    data_loaders = build_dataloaders(cfg=cfg.get('data_loaders'))
    model = build_model(cfg=cfg.get('model'))
    
    criterion = build_criterion(cfg=cfg.get('critersion'))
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


def getParse():
    
    parser = argparse.ArgumentParser(description="Adversarial Domain Adaptation (DA) Training Framework")
    
    parser.add_argument('--dataset', default = 'chest_xray',type=str, help = 'Dataset Name')
    
    parser.add_argument('--model', default = 'convnext',type=str, help = 'Dataset Name')
    parser.add_argument('--pretrained_path', default = None, type=str, help = 'Pretrained Model Weight')
    
    parser.add_argument('--critersion', default = 'BCEWithLogitsLoss', type=str, help = 'Loss Function')
    
    parser.add_argument('--pos-weights', nargs='+', type=float, required=False)
    parser.add_argument('--trainer', default = 'oracle', type=str, help = 'Trianer')
    
    parser.add_argument('--epochs', default=5, type=int, help = 'Trainer Epochs')
    parser.add_argument('--num_classes', default = 1, type=int, help = 'Numbers of classes')
        
    parser.add_argument('--expt', default = 'sur_oracle', type= str, help = 'Experiment Name')
    
    return parser.parse_args()

def main():
    
    args = getParse()
    
    with (
        open('./configs/base.yaml') as cfg, 
        open('./configs/dataset_cfg.yaml') as cfg_dataset,
        open('./configs/models_cfg.yaml') as cfg_model,
        open('./configs/critersion_cfg.yaml') as cfg_critersion,
        open('./configs/trainer_cfg.yaml') as cfg_trainer,
    ):
        
        cfg = edict(yaml.safe_load(cfg)).copy()
        
        cfg_dataset = edict(yaml.safe_load(cfg_dataset)).copy()
        cfg_model = edict(yaml.safe_load(cfg_model)).copy()
        cfg_critersion = edict(yaml.safe_load(cfg_critersion)).copy()
        cfg_trainer = edict(yaml.safe_load(cfg_trainer)).copy()
        
    cfg['dataset'] = cfg_dataset.get(args.dataset)

    print(cfg['dataset'])
    cfg['data_loaders']['name'] = cfg['dataset']['name']
    cfg['data_loaders']['root_dir'] = cfg['dataset']['root_dir']
    cfg['data_loaders']['task_names'] = cfg['dataset']['task_names']
    cfg['data_loaders']['subset'] = True
    
    print(cfg['data_loaders'])
    
    model: str = args.model or 'densenet'
    
    cfg['model'] = cfg_model.get(model.lower()) or {}
    cfg['model']['model_cfg']['num_classes'] = args.num_classes or 1
    
    cfg['critersion'] = cfg_critersion.get(args.critersion)
    cfg['critersion']['params']['pos_weights'] = args.pos_weights
    
    cfg['trainer'] = cfg_trainer.get(args.trainer)
    
    cfg['trainer']['params']['task_names'] = cfg['dataset']['task_names']
    cfg['trainer']['params']['num_epochs'] = args.epochs
    cfg['trainer']['params']['pretrained_path'] = args.pretrained_path
    cfg['trainer']['params']['expt'] = args.pretrained_path
    
    cfg['scheduler']['params']['T_max'] = cfg['trainer']['params']['num_epochs']
    
    cfg['trainer']['params']['expt_name'] = args.expt
    cfg['trainer']['params']['save_dir'] = cfg['save_dir']

    return run_supervised(cfg=cfg)

if __name__ == '__main__':
    main()