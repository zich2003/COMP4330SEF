import torch
from torchvision.datasets import ImageFolder
from torchvision.transforms import Resize, ToTensor, Normalize, Compose
from torch.utils.data import DataLoader
import os
import copy

train_transforms = Compose([ 
    Resize((224,224)),                                 
    ToTensor(),
    Normalize([0.485, 0.456, 0.406], [0.229, 0.225,0.225])
])

val_transforms = Compose([
    Resize((224,224)),
    ToTensor(),
    Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


transforms_data = {"train":train_transforms, "val": val_transforms}

def load_target(cfg:dict):
    cfg = copy.deepcopy(cfg)
    
    batch_size = cfg.get('batch_size', 64)
    num_workers = cfg.get('num_workers', 0)
    
    dataset_root_path = cfg.get('root', './data/chest_xray')
    img_datasets = {x:ImageFolder(root = os.path.join(dataset_root_path, x), transform=transforms_data[x]) for x in ['train','val']}

    data_loaders = {
        
        x:DataLoader(
            img_datasets[x],
            batch_size=batch_size,
            shuffle=True if x == 'train' else False,
            num_workers = num_workers,
            pin_memory=True
            
        ) for x in ['train','val']}
    
    return data_loaders