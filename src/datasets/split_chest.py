import os
from collections import defaultdict
import random
import shutil
import pandas as pd
import numpy as np

def split_chest(cfg):
    
    task_names = ['NORMAL', 'PNEUMONIA']
    sample_set = ['train', 'test']
    
    root_dir = cfg.get('root_dir', './data/chest_xray')
    random_seed = cfg.get("random_seed", 42)
    
    set_dict = {}
    
    for subset in sample_set:
        
        set_data = []
        
        for task_name in task_names:
            folder = os.path.join(root_dir, subset, task_name)
            samples = os.listdir(folder)

            for sample in samples:
                label = 1 if task_name == 'PNEUMONIA' else 0
                
                set_data.append({
                    'Local_Path': f'{subset}/{task_name}/{sample}',
                    'patient_id': sample.split(sep='-')[1],
                    'Pneumonia': label
                })
                
        set_dict[subset] = pd.DataFrame(set_data)
    
    complete_data = pd.concat([set_dict[subset] for subset in sample_set], ignore_index=True)
    
    patient_ids = np.array(complete_data['patient_id'])
    unique_ids = np.unique(patient_ids)
    
    np.random.seed(random_seed)
    np.random.shuffle(unique_ids)
    
    total_patients = len(unique_ids)
    
    train_split_idx = int(total_patients* 0.8)
    val_split_idx = int(total_patients* 0.9)
    test_patients = patient_ids[val_split_idx:]
    
     
    train_patients = unique_ids[:train_split_idx]
    val_patients = unique_ids[train_split_idx:val_split_idx]
    test_patients = unique_ids[val_split_idx:]
    
    complete_data.loc[complete_data['patient_id'].isin(train_patients), 'split'] = 'train'
    complete_data.loc[complete_data['patient_id'].isin(val_patients), 'split'] = 'val'
    complete_data.loc[complete_data['patient_id'].isin(test_patients), 'split'] = 'test'
          
    complete_data.to_csv(f'{root_dir}/data_split.csv')

    return None