import os
import random
import pandas as pd
import numpy as np


def split_chest(root_dir:str, random_seed):
    
    task_names = ['NORMAL', 'PNEUMONIA']
    sample_set = ['train', 'test']
    
    set_dict = {}

    for subset in sample_set:
        
        set_data = []
        
        for task_name in task_names:
            
            folder = os.path.join(root_dir, subset, task_name)
            
            if not os.path.exists(folder): continue
            
            samples = os.listdir(folder)
            
            for sample in samples:
                
                label = 1 if task_name == 'PNEUMONIA' else 0
                
                pid = sample.split('-')[1]
                
                set_data.append({
                    'image_path': os.path.join(folder, sample),
                    'patient_id': sample.split(sep='-')[1],
                    'label': label
                })
                
        set_dict[subset] = set_data
    
    
    train_size = int(len(set_dict['train']) * 0.9)

    patient_samples = defaultdict(list)
    
    for sample in set_dict['train']:
        patient_samples[sample['patient_id']].append(sample)
        
    train_set = []
    val_set = []
    
    for patient_id in patient_samples:
        
        if len(train_set) + len(patient_samples[patient_id]) <= train_size:
            train_set.extend(patient_samples[patient_id])
        else:
            val_set.extend(patient_samples[patient_id])
    
    random.seed(random_seed)
    
    print(f'RANDOM SEED: {random_seed}')
    
    random.shuffle(train_set)
    random.shuffle(val_set)
    
    train_df = pd.DataFrame(train_set)
    val_df = pd.DataFrame(val_set)
    test_df =  pd.DataFrame(set_dict['test'])
    
    train_df.to_csv(os.path.join(root_dir, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(root_dir, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(root_dir, 'test.csv'), index=False)
    
    return None 
    