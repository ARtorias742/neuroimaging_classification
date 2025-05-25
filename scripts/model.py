import torch
import torch.nn as nn
import torchvision.models as models

class ResNet3D(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(ResNet3D, self).__init__()
        # Load pretrained 3D ResNet (Note: PyTorch doesn't have a direct 3D ResNet pretrained model,
        # so you may need to use a custom pretrained 3D model or adapt a 2D ResNet)
        self.resnet = models.resnet18(pretrained=pretrained)
        # Modify first layer for 3D input (1 channel)
        self.resnet.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # Modify final layer for classification
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.resnet(x)