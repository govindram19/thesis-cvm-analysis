import torch
import torch.nn as nn

class SmallCNN(nn.Module):
    def __init__(self, in_ch=1, feat_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, feat_dim), nn.ReLU()
        )

    def forward(self, x):
        return self.fc(self.net(x))

class DualBranchCNN(nn.Module):
    def __init__(self, num_classes=6, feat_dim=64):
        super().__init__()
        self.c3 = SmallCNN(in_ch=1, feat_dim=feat_dim)
        self.c4 = SmallCNN(in_ch=1, feat_dim=feat_dim)
        self.head = nn.Sequential(
            nn.Linear(2*feat_dim, 64), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, x_c3, x_c4):
        f3 = self.c3(x_c3)
        f4 = self.c4(x_c4)
        f = torch.cat([f3, f4], dim=1)
        return self.head(f)
