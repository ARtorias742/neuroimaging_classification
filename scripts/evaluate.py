import torch
from torch.utils.data import DataLoader
from dataset import MRIDataset
from model import ResNet3D
from sklearn.metrics import accuracy_score, classification_report
import yaml
import os

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def evaluate():
    config = load_config("../configs/config.yaml")
    
    # Load dataset
    dataset = MRIDataset(config['data']['processed_dir'], config['data']['labels_file'])
    dataloader = DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=False)
    
    # Load model
    model = ResNet3D(num_classes=config['model']['num_classes'], pretrained=False)
    model.load_state_dict(torch.load(os.path.join(config['training']['checkpoint_dir'], "model_epoch_50.pth")))
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    # Evaluate
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=['Parkinsons', 'MS', 'Healthy'])
    
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:\n", report)

if __name__ == "__main__":
    evaluate()