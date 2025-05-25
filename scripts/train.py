import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm
from dataset import MRIDataset
from model import ResNet3D
import logging
import os

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def train():
    config = load_config("../configs/config.yaml")
    
    # Setup logging
    logging.basicConfig(filename=os.path.join(config['training']['log_dir'], 'training.log'), level=logging.INFO)
    
    # Dataset and DataLoader
    dataset = MRIDataset(config['data']['processed_dir'], config['data']['labels_file'])
    dataloader = DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=True)
    
    # Model, loss, optimizer
    model = ResNet3D(num_classes=config['model']['num_classes'], pretrained=config['model']['pretrained'])
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    
    # Training loop
    for epoch in range(config['training']['epochs']):
        model.train()
        running_loss = 0.0
        for inputs, labels in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        epoch_loss = running_loss / len(dataloader)
        logging.info(f"Epoch {epoch+1}, Loss: {epoch_loss:.4f}")
        
        # Save checkpoint
        torch.save(model.state_dict(), os.path.join(config['training']['checkpoint_dir'], f"model_epoch_{epoch+1}.pth"))

if __name__ == "__main__":
    train()