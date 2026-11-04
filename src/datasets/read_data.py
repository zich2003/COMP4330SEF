from typing import List, Literal
import os
from PIL import Image
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose


class CrossDomainDataset(Dataset):
    """
    
    CheXpert binary/multi-task classification dataset.
    Requires pre‑filtered CSV with labels {0,1}.
    
    """

    def __init__(
        self,
        csv_path: str,
        imageRoot: str,
        split: Literal["train", "val", "test"],
        transform,
        task_names: List[str],
        
    ):
        
        self.csv_path = csv_path
        self.imageRoot = imageRoot
        self.transform = transform
        self.disease_name = task_names

        raw_df = pd.read_csv(self.csv_path)

        if split == "train":
            self.df = raw_df[raw_df["split"] == "train"].reset_index(drop=True)
            
        else:
            self.df = raw_df[raw_df["split"] == split].reset_index(drop=True)

        valid_mask = (self.df[self.disease_name].notna() & (self.df[self.disease_name] != -1)).any(axis=1)
        self._check_col_exists()
        
        self.df = self.df[valid_mask].reset_index(drop=True)

    def _check_col_exists(self) -> None:
        
        """Validate target pathology column exists."""
        
        for disease in self.disease_name:
            
            if disease not in self.df.columns:
                raise KeyError(
                    f"Column `{disease}` missing in DataFrame. "
                    f"Available cols: {list(self.df.columns)}"
                )


    def __len__(self) -> int:
        """Return total sample count."""
        return len(self.df)

    def __getitem__(self, index: int):
        """Return (image tensor, label tensor)."""
        row = self.df.iloc[index]
        img_path = os.path.join(self.imageRoot, row["Local_Path"])

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        if len(self.disease_name) == 1:

            val = row[self.disease_name[0]]
            label = torch.tensor(float(val), dtype=torch.float32)
        
        else:
            label_values = row[self.disease_name].values.astype(np.float32)
            label = torch.tensor(label_values, dtype=torch.float32)

        return image, label