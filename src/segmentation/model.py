import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1, 1, 0, bias=True),
                                 nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1, 1, 0, bias=True),
                                 nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, 1, 0, bias=True),
                                 nn.BatchNorm2d(1),
                                 nn.Sigmoid())

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = F.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class AttentionUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, 1, 1), nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU()
        )
        self.pool3 = nn.MaxPool2d(2)

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU()
        )

        self.up3  = nn.ConvTranspose2d(512, 256, 2, 2)
        self.att3 = AttentionBlock(256, 256, 128)
        self.dec3 = nn.Sequential(
            nn.Conv2d(512, 256, 3, 1, 1), nn.ReLU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU()
        )

        self.up2  = nn.ConvTranspose2d(256, 128, 2, 2)
        self.att2 = AttentionBlock(128, 128, 64)
        self.dec2 = nn.Sequential(
            nn.Conv2d(256, 128, 3, 1, 1), nn.ReLU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(128, 128, 3, 1, 1), nn.ReLU()
        )

        self.up1  = nn.ConvTranspose2d(128, 64, 2, 2)
        self.att1 = AttentionBlock(64, 64, 32)
        self.dec1 = nn.Sequential(
            nn.Conv2d(128, 64, 3, 1, 1), nn.ReLU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU()
        )

        self.final = nn.Conv2d(64, out_ch, 1)

    def forward(self, x):
        x1 = self.conv1(x); x2 = self.pool1(x1)
        x3 = self.conv2(x2); x4 = self.pool2(x3)
        x5 = self.conv3(x4); x6 = self.pool3(x5)

        x7 = self.conv4(x6)

        u3 = self.up3(x7)
        a3 = self.att3(u3, x5)
        d3 = self.dec3(torch.cat([u3, a3], dim=1))

        u2 = self.up2(d3)
        a2 = self.att2(u2, x3)
        d2 = self.dec2(torch.cat([u2, a2], dim=1))

        u1 = self.up1(d2)
        a1 = self.att1(u1, x1)
        d1 = self.dec1(torch.cat([u1, a1], dim=1))

        return self.final(d1)  # logits
