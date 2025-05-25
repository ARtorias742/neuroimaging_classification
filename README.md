# Neuroimaging-Based Disease Classification

Classify neurological disorders (e.g., Parkinson's, Multiple Sclerosis) using MRI/fMRI scans with a deep learning model.

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Download dataset (e.g., OpenNeuro/ADNI) and place in `data/raw/`.
3. Create `data/labels.csv` with columns: `subject_id`, `label`.
4. Update `configs/config.yaml` with appropriate paths and settings.

## Usage
1. Preprocess data: `python scripts/preprocess.py`
2. Train model: `python scripts/train.py`
3. Evaluate model: `python scripts/evaluate.py`

## Notes
- Uses 3D ResNet with transfer learning (pretrained weights need to be sourced or trained).
- Preprocessing includes skull-stripping and normalization.
- Adjust `label_map` in `dataset.py` based on your dataset labels.