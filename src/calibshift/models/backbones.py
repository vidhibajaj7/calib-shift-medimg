import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class PretrainedResNet18(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        # Load standard ImageNet-pretrained ResNet18
        self.resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        
        # Replace the final linear head for our medical binary task (tumor vs benign)
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.resnet(x)
