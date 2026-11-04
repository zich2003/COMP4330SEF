from torchvision.transforms import Resize, ToTensor, Normalize, Compose
from torch.utils.data import DataLoader
import copy
from datasets.read_data import CrossDomainDataset
import os

train_transforms = Compose([ 
    Resize((224, 224)),                                 
    ToTensor(),
    Normalize([0.485, 0.456, 0.406], [0.229, 0.225, 0.225])
])

val_transforms = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_transforms = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transforms = {
    'train': train_transforms,
    'val': val_transforms,
    'test': test_transforms
}


def loader_orcl(cfg: dict):
    cfg = copy.deepcopy(cfg)

    batch_size = cfg.get('batch_size', 64)
    num_workers = cfg.get('num_workers', 0)
    dataset_root_path = cfg.get('root_dir', './data/chest_xray')
    task_names = cfg.get('task_names')

    print('ROOT: ', dataset_root_path)
    
    raw_dataset = 'data_split'


    dataset = {
        
        x: CrossDomainDataset(
            csv_path=os.path.join(dataset_root_path, f'{raw_dataset}.csv'),
            transform = transforms[x],
            split=x,
            imageRoot=dataset_root_path,
            task_names=task_names
            
        ) for x in ['train', 'val', 'test']
    } 


    data_loaders = {
        
        x: DataLoader(
            
            dataset[x],
            batch_size=batch_size,
            shuffle=True if x == 'train' else False,
            num_workers=num_workers,
            pin_memory=True
            
        ) for x in ['train', 'val', 'test']
    }
    
    return data_loaders