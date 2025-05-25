import torch
from torch.utils.data import Dataset
import nibabel as nib
import pandas as pd
import os

class MRIDataset(Dataset):
    def __init__(self, data_dir, labels_file, transform=None):
        self.data_dir = data_dir
        self.labels_df = pd.read_csv(labels_file)
        self.transform = transform
        self.label_map = {'Parkinsons': 0, 'MS': 1, 'Healthy': 2}  # Adjust based on dataset

    def __len__(self):
        return len(self.labels_df)

    def __getitem__(self, idx):
        subject_id = self.labels_df.iloc[idx]['subject_id']
        label = self.label_map[self.labels_df.iloc[idx]['label']]
        
        img_path = os.path.join(self.data_dir, f"{subject_id}_processed.nii.gz")
        img = nib.load(img_path).get_fdata()
        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)  # Add channel dimension
        
        if self.transform:
            img = self.transform(img)
        
        return img, label