import numpy as np
import torch
from torch.utils.data import Dataset
import cv2

class PatchPairDataset(Dataset):
    """
    Expects arrays:
      c3: (N,H,W) float in [0,1] or uint8
      c4: (N,H,W) float in [0,1] or uint8
      y : (N,) int in [0..5]
    """
    def __init__(self, c3, c4, y, out_size=128):
        self.c3 = c3
        self.c4 = c4
        self.y = y.astype(np.int64)
        self.out_size = out_size

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        a = self.c3[i]
        b = self.c4[i]
        if a.shape[0] != self.out_size:
            a = cv2.resize(a, (self.out_size, self.out_size), interpolation=cv2.INTER_AREA)
        if b.shape[0] != self.out_size:
            b = cv2.resize(b, (self.out_size, self.out_size), interpolation=cv2.INTER_AREA)

        # ensure float32 and add channel
        a = torch.from_numpy(a.astype(np.float32)).unsqueeze(0)
        b = torch.from_numpy(b.astype(np.float32)).unsqueeze(0)
        y = torch.tensor(self.y[i], dtype=torch.long)
        return a, b, y
