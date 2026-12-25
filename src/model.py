import torch
from torch import nn

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 12 * 12, 128)
        self.fc2 = nn.Linear(128, 43)          # 43 sign classes

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))   # 48x48 -> 24x24
        x = self.pool(self.relu(self.conv2(x)))   # 24x24 -> 12x12
        x = x.flatten(1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)
class BetterCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 43),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
    
if __name__ == "__main__":
    model = SimpleCNN()
    x = torch.rand(8, 3, 48, 48)      # 8 fake images
    print(model(x).shape)