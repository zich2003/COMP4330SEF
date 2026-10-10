import os
from collections import defaultdict
import random
import shutil

def split_chest_data(root_dir:str):
    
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