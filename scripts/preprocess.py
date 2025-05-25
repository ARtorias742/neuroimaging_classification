import os
import nibabel as nib
import numpy as np
from nilearn.image import resample_img
from nilearn.input_data import NiftiMasker
import pandas as pd
import yaml
from tqdm import tqdm

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def preprocess_mri(input_path, output_path, target_shape):
    # Load MRI
    img = nib.load(input_path)
    
    # Skull-stripping using NiftiMasker
    masker = NiftiMasker(standardize=True, detrend=True)
    masked_data = masker.fit_transform(img)
    masked_img = masker.inverse_transform(masked_data)
    
    # Resample to target shape
    resampled_img = resample_img(masked_img, target_affine=np.eye(3), target_shape=target_shape)
    
    # Normalize intensities to [0, 1]
    data = resampled_img.get_fdata()
    data = (data - data.min()) / (data.max() - data.min() + 1e-8)
    
    # Save preprocessed image
    nib.save(nib.Nifti1Image(data, resampled_img.affine), output_path)

def main():
    config = load_config("../configs/config.yaml")
    raw_dir = config['data']['raw_dir']
    processed_dir = config['data']['processed_dir']
    target_shape = tuple(config['data']['image_size'])
    
    os.makedirs(processed_dir, exist_ok=True)
    
    # Assume labels.csv has columns: 'subject_id', 'label'
    labels_df = pd.read_csv(config['data']['labels_file'])
    
    for subject_id in tqdm(labels_df['subject_id'], desc="Preprocessing"):
        input_path = os.path.join(raw_dir, f"{subject_id}.nii.gz")
        output_path = os.path.join(processed_dir, f"{subject_id}_processed.nii.gz")
        if os.path.exists(input_path):
            preprocess_mri(input_path, output_path, target_shape)

if __name__ == "__main__":
    main()