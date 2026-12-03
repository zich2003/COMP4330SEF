from ast import Dict
from email.policy import default

from models import build_model
from easydict import EasyDict as edict
from data_loaders import build_dataloaders
import pprint
import yaml

from datasets import split_dataset
import argparse

import torch
import numpy as np
from sklearn.metrics import roc_auc_score, classification_report

import os
import pandas as pd

def eval_metrics(y_true, y_pred):
    if hasattr(y_true, 'detach'):
        y_true = y_true.detach().cpu()

    if hasattr(y_pred, 'detach'):
        y_pred = y_pred.detach().cpu()

    y_true = np.array(y_true).ravel().astype(int)
    y_pred = np.array(y_pred).ravel().astype(float)

    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        print(
            f'⚠️ Warning: 真实标签 y_true 仅包含单一类别 {unique_classes}，无法计算'
            ' ROC-AUC，已安全返回 0.0。'
        )
        print(
            '(这通常意味着测试集图片路径未对上，或者正样本被过滤逻辑全部删除了)'
        )
        return 0.0

    # 3. 计算 ROC-AUC
    try:
        return roc_auc_score(y_true, y_pred)
    except ValueError as e:
        print(f'⚠️ Warning: roc_auc_score 计算出错: {e}')
        return 0.0


def run_evaluate(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataloaders = build_dataloaders(cfg=cfg.get('data_loaders'))
    test_loader = dataloaders['test']

    model = build_model(cfg=cfg.get('model')).to(device)
    pretrained_path = cfg.get(
        'pretrained_path', './checkpoints/ConvNeXt_tu_bound.pth'
    )

    if os.path.exists(pretrained_path):
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f'Successfully loaded model weights from {pretrained_path}')
        
    else:
        print(
            f'⚠️ Warning: Checkpoint not found at {pretrained_path}, using random weights.'
        )

    model.eval()
    
    all_probs = []
    all_targets = []
    all_preds = []
    
    
    threshold = 0.3
    
    print('Starting evaluation on test set...')

    with torch.inference_mode():
        
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device).float()

            with torch.amp.autocast(device.type):
                _, logits = model(images)

                if logits.shape[-1] == 1 and labels.ndim == 1:
                    logits = logits.squeeze(-1)

                probs = torch.sigmoid(logits)

            all_probs.append(probs.detach().cpu())
            all_targets.append(labels.cpu())
            
            preds = (probs > threshold).long()
            all_preds.extend(preds.cpu().tolist())
    
    val_probs = torch.cat(all_probs, dim=0).numpy()
    val_targets = torch.cat(all_targets, dim=0).numpy()
    val_preds = np.array(all_preds)
    
    test_auc = eval_metrics(val_targets, val_probs)
    cls_rp = classification_report(val_targets, val_preds, target_names=cfg.get('task_names'))
    
     
    print(f'=============================================')
    print(f' Test Evaluation Result | ROC-AUC: {test_auc:.4f}')
    print(f'=============================================')
    
    print(f'=============================================')
    print(f' Test Evaluation Result | Classification Report')
    print(cls_rp)
    print(f'=============================================')
    
    result_df = {
        'prob': val_probs,
        'labels': val_targets
    }
    
    model_name = cfg.get('model').get('name')
    
    df = pd.DataFrame(result_df)
    output_dir = f'./checkpoints/{model_name}/analyze'
    f_name = cfg.get('experiment_name')
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    df.to_csv(f'{output_dir}/{f_name}.csv')
    
    
    return test_auc


def getParse():
  parser = argparse.ArgumentParser(
      description='Adversarial Domain Adaptation (DA) Evaluation Framework'
  )

  parser.add_argument(
        '--dataset', default='chest_xray', type=str, help='Dataset Name'
  )
  parser.add_argument(
        '--model', default='convnext', type=str, help='Model Name'
  )
  parser.add_argument(
        '--pretrained_path', default=None, type=str, help='Pretrained Model Weight'
  )
  
  parser.add_argument(
        '--experiment_name', default=None, type=str, help='Experiment Name'
    )

  return parser.parse_args()


def main():
    
    args = getParse()

    with (
        open('./configs/base.yaml') as cfg,
        open('./configs/dataset_cfg.yaml') as cfg_dataset,
        open('./configs/models_cfg.yaml') as cfg_model,
    ):
        cfg = edict(yaml.safe_load(cfg)).copy()
        cfg_dataset = edict(yaml.safe_load(cfg_dataset)).copy()
        cfg_model = edict(yaml.safe_load(cfg_model)).copy()

    cfg['dataset'] = cfg_dataset.get(args.dataset)

    cfg['data_loaders']['name'] = cfg['dataset']['name']
    cfg['data_loaders']['root_dir'] = cfg['dataset']['root_dir']
    cfg['data_loaders']['task_names'] = cfg['dataset']['task_names']

   
    cfg['task_names'] = ['Normal', 'Pneumonia']

    model_name_lower = (args.model).lower()
    cfg['model'] = cfg_model.get(model_name_lower) or {}
    cfg['model']['name'] = args.model
    
    cfg['pretrained_path'] = args.pretrained_path
    cfg['experiment_name'] = args.experiment_name
    
    return run_evaluate(cfg=cfg)


if __name__ == '__main__':
  main()