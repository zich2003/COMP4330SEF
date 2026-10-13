import os
import random
import pandas as pd
from collections import defaultdict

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
                    'patient_id': pid,
                    'label': label
                })
                
        set_dict[subset] = set_data

    rng = random.Random(random_seed)

    print(f'RANDOM SEED: {random_seed}')

    train_size = int(len(set_dict['train']) * 0.9)
    patient_samples = defaultdict(list)
    
    for sample in set_dict['train']:
        
        patient_samples[sample['patient_id']].append(sample)

    pid_list = list(patient_samples.keys())
    rng.shuffle(pid_list)

    train_set = []
    val_set = []
    
    for pid in pid_list:
        
        if len(train_set) + len(patient_samples[pid]) <= train_size:
            
            train_set.extend(patient_samples[pid])
        else:
            
            val_set.extend(patient_samples[pid])

    train_df = pd.DataFrame(train_set)
    val_df = pd.DataFrame(val_set)
    test_df = pd.DataFrame(set_dict['test'])

    assert set(train_df["patient_id"]).isdisjoint(set(val_df["patient_id"])), "patient leak!"

    train_df.to_csv(os.path.join(root_dir, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(root_dir, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(root_dir, 'test.csv'), index=False)
    
    return None
    
""" def split_chest_data(root_dir:str):
    
    check_files = [
        os.path.isdir(os.path.join(root_dir, 'train')),
        os.path.isdir(os.path.join(root_dir, 'val')),
        os.path.isdir(os.path.join(root_dir, 'test')),
    ]
    
    if all(check_files):
        print("Dataset already split. Skipping...")
        return None
    
    RANDOM_STATE = 42
    task_names = ['NORMAL', 'PNEUMONIA']

    patient_samples = defaultdict(list)
    
    for task in task_names:
        train_task_dir = os.path.join(root_dir, 'train', task)
        if not os.path.exists(train_task_dir):
            print(f"Path {train_task_dir} does not exist!")
            return None
            
        imgs = os.listdir(train_task_dir)
        
        for img in imgs:
            parts = img.split(sep='-')
            if len(parts) >= 2:
                patient_id = parts[1]
                patient_samples[patient_id].append((task, img))
                
    all_patient_ids = list(patient_samples.keys())
    
    random.seed(RANDOM_STATE)
    random.shuffle(all_patient_ids)
    
    split_index = int(len(all_patient_ids) * 0.9)
    val_pids = set(all_patient_ids[split_index:]) 
    
    val_counts = {task: 0 for task in task_names}
    
    for pid, samples in patient_samples.items():
        if pid in val_pids:

            for task, img in samples:
                src_path = os.path.join(root_dir, 'train', task, img)
                val_task_dir = os.path.join(root_dir, 'val', task)
                

                os.makedirs(val_task_dir, exist_ok=True)
                
                if os.path.exists(src_path):
                    shutil.move(src_path, val_task_dir)
                    val_counts[task] += 1

    for task in task_names:
        print(f"[{task}] Successfully moved {val_counts[task]} validation samples.")
        
    print(f"Global patient-level split completed. Total validation patients: {len(val_pids)}")
    return None
 """