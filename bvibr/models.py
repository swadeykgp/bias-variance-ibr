"""TinyCNN recovered from jsa_poc.ipynb, cell index 3."""
import torch.nn as nn

# ===============================
# Cell 4: Tiny CNN (SAFE for deep models)
# ===============================
class TinyCNN(nn.Module):
    def __init__(self, depth=4, width=64, num_classes=10):
        super().__init__()
        layers = []
        in_ch = 3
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
