
from torchvision.transforms import Resize, ToTensor, Normalize, Compose, transforms
from torch.utils.data import DataLoader
import os
import copy

import pandas as pd
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

class ChestXray(Dataset):
    def __init__(self, root_path, subset="train", transform=None):
        self.root_path = Path(root_path)

        csv_path = os.path.join(root_path, f"{subset}.csv")
        self.data = pd.read_csv(csv_path)

        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        image_path = Path(row["image_path"])

        if not image_path.is_absolute() and not image_path.exists():
            image_path = self.root_path / image_path

        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = int(row["label"])

        return image, label
    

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
    
    img_datasets = {
        x:ChestXray(root_path = dataset_root_path, transform=transforms_data[x]) for x in ['train','val']
    }

    data_loaders = {
        
        x:DataLoader(
            img_datasets[x],
            batch_size=batch_size,
            shuffle=True if x == 'train' else False,
            num_workers = num_workers,
            pin_memory=True
            
        ) for x in ['train','val']}
    
    return data_loaders