from ntpath import sep
import os
import pandas as pd
import numpy as np

def split_chexpert(cfg):
      
      root_dir = cfg.get("root_dir", "./data/CheXpert-v1.0-small")
      random_seed = cfg.get("random_seed", 42)
      np.random.seed(random_seed)
      
      raw_train = pd.read_csv(os.path.join(root_dir, 'train.csv')).copy()
      raw_valid = pd.read_csv(os.path.join(root_dir, 'valid.csv')).copy()
      
      complete_data = pd.concat([raw_train, raw_valid], axis=0)
            
      df_filtered = complete_data[complete_data["Frontal/Lateral"] == "Frontal"].copy()
      
      df_filtered['Local_Path'] = df_filtered['Path'].str.replace('CheXpert-v1.0-small/', '' ,regex=False)
      df_filtered['patient_id'] = df_filtered['Path'].str.extract(r'patient(\d+)', expand=False).astype(int)
      
      patient_ids = df_filtered['patient_id'].unique()
      np.random.shuffle(patient_ids)
      
      total_patients = len(patient_ids)

      train_split_idx = int(total_patients * 0.8)
      val_split_idx = int(total_patients * 0.9)

      train_patients = patient_ids[:train_split_idx]
      val_patients = patient_ids[train_split_idx:val_split_idx]
      test_patients = patient_ids[val_split_idx:]
      
      train_subset = patient_ids[:int(train_split_idx * 0.25)]
      
      df_filtered.loc[df_filtered['patient_id'].isin(train_patients), 'split'] = 'train'
      df_filtered.loc[df_filtered['patient_id'].isin(val_patients), 'split'] = 'val'
      df_filtered.loc[df_filtered['patient_id'].isin(test_patients), 'split'] = 'test'
      
      df_filtered.loc[df_filtered['patient_id'].isin(train_subset), 'subset'] = True
      df_filtered.to_csv(f'{root_dir}/data_split.csv')


