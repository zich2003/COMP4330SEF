"""用凍結的模型特徵測量來源域和目標域的可分性。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Subset

from data_loaders import build_dataloaders
from models import build_model
from models.d_classifier import DomainClassifier


@torch.no_grad()
def extract_features(encoder, dataset, indices, device):
    loader = DataLoader(Subset(dataset, indices), batch_size=64)
    embeddings = []
    for images, _ in loader:
        features, _ = encoder(images.to(device))
        embeddings.append(features.flatten(1))
    return torch.cat(embeddings)


def main():
    with open('configs/models_cfg.yaml', encoding='utf-8') as file:
        models = yaml.safe_load(file)
        
    parser = argparse.ArgumentParser(description='Measure source/target domain separability.')
    parser.add_argument('--model', choices=sorted(models), default='resnet')
    
    args = parser.parse_args()
    print(f'Feature model: {args.model}', flush=True)

    with open('configs/dataset_cfg.yaml', encoding='utf-8') as file:
        config = yaml.safe_load(file)['adv']

    loaders = build_dataloaders(config)
    rng = np.random.default_rng(config['random_seed'])
    torch.manual_seed(config['random_seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder = build_model(models[args.model]).eval().requires_grad_(False).to(device)

    transform = loaders['test']['tgt'].dataset.transform
    features, domain_labels = {}, {}
    
    for split, limit in [('train', 256), ('test', 128)]:
        datasets = [loaders[split][domain].dataset for domain in ('sur', 'tgt')]
        # 兩域使用同一種影像前處理，並匹配肺炎標籤比例。
        groups = [[np.flatnonzero(ds.df['Pneumonia'].to_numpy() == label)
                   for label in (0, 1)] for ds in datasets]
        
        count = min(limit, *(len(group) for domain in groups for group in domain))
        
        if count == 0:
            raise ValueError(f'{split}: each domain needs both pneumonia labels.')
        
        embeddings = []
        for dataset, domain in zip(datasets, groups):
            dataset.transform = transform
            indices = np.concatenate([rng.choice(group, count, replace=False) for group in domain])
            embeddings.append(extract_features(encoder, dataset, indices.tolist(), device))
            
        features[split] = torch.cat(embeddings)
        domain_labels[split] = np.repeat([0, 1], 2 * count)
        print(f'{split}: {2 * count} images per domain', flush=True)

    # 只訓練現有的域分類器，特徵模型保持固定。
    train_x = features['train']
    train_y = torch.as_tensor(domain_labels['train'], dtype=torch.float32, device=device)
    classifier = DomainClassifier(train_x.shape[1]).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    
    for _ in range(10):
        for batch in torch.randperm(len(train_x), device=device).split(64):
            optimizer.zero_grad()
            loss = loss_fn(classifier(train_x[batch]).squeeze(1), train_y[batch])
            loss.backward()
            optimizer.step()

    classifier.eval()
    with torch.inference_mode():
        probabilities = classifier(features['test']).squeeze(1).sigmoid().cpu().numpy()
        
    predictions = probabilities >= 0.5
    labels = domain_labels['test']
    print(f'Test accuracy: {accuracy_score(labels, predictions):.2%} (chance: 50%)')
    print(f'Test ROC-AUC: {roc_auc_score(labels, probabilities):.4f}')
    print('Confusion matrix (rows: actual, columns: predicted; source=0, target=1):')
    print(confusion_matrix(labels, predictions))

    # prob 是屬於目標域的機率，labels 是實際的域標籤。
    output = Path('checkpoints') / type(encoder).__name__ / 'analyze' / 'd_classifier_prob.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'prob': probabilities, 'labels': labels}).to_csv(output, index=False)
    print(f'Saved: {output}')


if __name__ == '__main__':
    main()
