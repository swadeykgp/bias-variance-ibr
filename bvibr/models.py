"""Compact convolutional model for 32 x 32 RGB image classification."""
import torch.nn as nn

class TinyCNN(nn.Module):
    def __init__(self, depth=4, width=64, num_classes=10):
        super().__init__()
        layers = []
        in_ch = 3
        if min(depth, width, num_classes) < 1: raise ValueError("Dimensions must be positive")
        for i in range(depth):
            layers.append(nn.Conv2d(in_ch, width, 3, padding=1))
            layers.append(nn.ReLU())
            # Only pool while spatial size > 1
            if i < 4:  # max 4 pools for CIFAR-10
                layers.append(nn.MaxPool2d(2))
            in_ch = width

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(width, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class TinyMLP(nn.Module):
    """Small configurable classifier for flattened inputs."""
    def __init__(self, depth=1, width=32, input_dim=64, num_classes=10):
        super().__init__()
        if min(depth,width,input_dim,num_classes) < 1: raise ValueError('Dimensions must be positive')
        layers = [nn.Flatten()]
        for _ in range(depth):
            layers.extend([nn.Linear(input_dim,width),nn.ReLU()]); input_dim=width
        layers.append(nn.Linear(width,num_classes))
        self.network=nn.Sequential(*layers)
    def forward(self,x): return self.network(x)
