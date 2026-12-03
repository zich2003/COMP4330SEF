"""Evaluate source-only and DANN on the same CheXpert test set."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn.functional import linear
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from data_loaders.loader_orcl import test_transforms
from datasets.read_data import CrossDomainDataset
from models import build_model

MODEL_NAMES = {'resnet': 'ResNet', 'densenet': 'DenseNet', 'convnext': 'ConVNeXt'}


def read_config(name):
    with (ROOT / 'configs' / name).open(encoding='utf-8') as file:
        return yaml.safe_load(file)


@torch.inference_mode()
def predict(loader, models, head, pneumonia_index, device):
    labels = []
    scores = {name: [] for name in models}
    weight, bias = head
    for images, targets in loader:
        images = images.to(device)
        labels.append(targets)
        for name, model in models.items():
            features, pneumonia = model(images)
            logits = linear(features, weight, bias)

            logits[:, pneumonia_index] = pneumonia[:, 0]
            scores[name].append(logits.sigmoid().cpu())
    return torch.cat(labels).numpy(), {
        name: torch.cat(batches).numpy() for name, batches in scores.items()
    }


def compare(tasks, labels, scores):
    rows = []
    for index, task in enumerate(tasks):

        valid = np.isin(labels[:, index], [0, 1])
        truth = labels[valid, index]
        n_positive = int(truth.sum())
        n_negative = len(truth) - n_positive
        row = dict(
            pathology=task,
            classifier_head='native pneumonia' if task == 'Pneumonia' else 'shared frozen probe',
            n_valid=len(truth), n_positive=n_positive, n_negative=n_negative,
        )
        for name, predictions in scores.items():
            probs = predictions[valid, index]
            if not np.isfinite(probs).all():
                raise ValueError(f'{name}: non-finite predictions for {task}')

            auc = ap = np.nan
            if n_positive and n_negative:
                auc = roc_auc_score(truth, probs)
                ap = average_precision_score(truth, probs)
            row.update({f'{name}_roc_auc': auc, f'{name}_ap': ap})
        row['delta_roc_auc'] = row['dann_roc_auc'] - row['sur_only_roc_auc']
        row['delta_ap'] = row['dann_ap'] - row['sur_only_ap']
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=str.lower, choices=MODEL_NAMES, default='resnet')
    parser.add_argument('--source-weights', type=Path)
    parser.add_argument('--dann-weights', type=Path)
    parser.add_argument('--head-weights', type=Path, help='Source multi-label checkpoint')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()

    name = MODEL_NAMES[args.model]
    checkpoint_dir = ROOT / 'checkpoints' / name
    weights = checkpoint_dir / 'weights'
    checkpoints = {
        'sur_only': args.source_weights or weights / f'{name}_sur_only.pth',
        'dann': args.dann_weights or weights / f'{name}_dann.pth',
    }
    head_path = args.head_weights or weights / f'{name}_sur_only_pretrained.pth'
    for path in (*checkpoints.values(), head_path):
        if not path.is_file():
            parser.error(f'checkpoint not found: {path}')

    data_cfg = read_config('dataset_cfg.yaml')['chexpert']
    tasks = data_cfg['task_names']
    image_root = ROOT / data_cfg['root_dir']
    dataset = CrossDomainDataset(
        csv_path=str(image_root / 'data_split.csv'),
        imageRoot=str(image_root),
        split='test',
        transform=test_transforms,
        task_names=tasks,
    )
    if not len(dataset):
        raise ValueError('CheXpert test set has no labeled images.')
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_cfg = read_config('models_cfg.yaml')[args.model]
    model_cfg['model_cfg']['num_classes'] = 1
    models = {}
    for method, path in checkpoints.items():
        model = build_model(model_cfg)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        models[method] = model.eval().to(device)

    state = torch.load(head_path, map_location='cpu', weights_only=True)
    weight, bias = state['classifier.weight'], state['classifier.bias']
    expected = (len(tasks), models['sur_only'].classifier.in_features)
    if weight.shape != expected or bias.shape != (len(tasks),):
        raise ValueError(f'Expected a source classifier of shape {expected}; check --head-weights.')
    head = weight.to(device), bias.to(device)

    print(f'Evaluating {name} on {len(dataset):,} CheXpert test images ({device}).', flush=True)
    labels, scores = predict(loader, models, head, tasks.index('Pneumonia'), device)
    results = compare(tasks, labels, scores)
    output = checkpoint_dir / 'analyze' / 'dann_source_pathologies.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False, float_format='%.4f')
    print(results.to_string(index=False, float_format='{:.4f}'.format))
    print(f'Saved: {output}')


if __name__ == '__main__':
    main()
