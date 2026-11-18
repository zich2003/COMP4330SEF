from torch.utils.data import DataLoader
from torchvision.transforms import Resize, ToTensor, Normalize, Compose
from datasets.read_data import CrossDomainDataset
import copy
import os


# Transforms
train_transforms = Compose([
    Resize((224, 224)),
    ToTensor(),
    
    Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.225, 0.225]
    )
])

val_transforms = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def loader_adv(cfg: dict):

    cfg = copy.deepcopy(cfg)
    

    batch_size = cfg.get('batch_size', 64)
    num_workers = cfg.get('num_workers', 0)
    
    source_root = cfg['root_dir'].get('source_root', './data/CheXpert-v1.0-small')
    target_root = cfg['root_dir'].get('target_root', './data/chest_xray')
    
    task_names = cfg.get('task_names')

    sur_csv_path = os.path.join(source_root, 'data_split.csv')
    tgt_csv_path = os.path.join(target_root, 'data_split.csv')
    
    # Source: Adult
    source_train = CrossDomainDataset(
        csv_path=sur_csv_path,
        transform=train_transforms,
        split='train',
        imageRoot=source_root,
        task_names=task_names,
    )

    source_val = CrossDomainDataset(
        csv_path=sur_csv_path,
        transform=val_transforms,
        split='val',
        imageRoot=source_root,
        task_names=task_names,
    )
    
    source_test = CrossDomainDataset(
            csv_path=sur_csv_path,
            transform=val_transforms,
            split='test',
            imageRoot=source_root,
            task_names=task_names,
        )
    

    # Target: Pediatric
    target_train = CrossDomainDataset(
        csv_path=tgt_csv_path,
        transform=train_transforms,
        split='train',
        imageRoot=target_root,
        task_names=task_names,
    )

    target_val = CrossDomainDataset(
        csv_path=tgt_csv_path,
        transform=val_transforms,
        split='val',
        imageRoot=target_root,
        task_names=task_names,
    )
    
    target_test = CrossDomainDataset(
        csv_path=tgt_csv_path,
        transform=val_transforms,
        split='test',
        imageRoot=target_root,
        task_names=task_names,
    )

    data_loaders = {

        'train': {
            'sur': DataLoader(
                source_train,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=True
            ),

            'tgt': DataLoader(
                target_train,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=True
            )
        },

        'val': {
            'sur': DataLoader(
                source_val,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            ),

            'tgt': DataLoader(
                target_val,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )
            
            
        },
        
        'test':{
            
            'sur': DataLoader(
                    source_test,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=True
                ),
            
            'tgt': DataLoader(
                target_test,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )
        }
    }

    return data_loaders