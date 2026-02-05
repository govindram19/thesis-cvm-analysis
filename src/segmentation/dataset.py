from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torch
from torchvision import transforms

class SegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, img_size=512):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.t_img = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_size, img_size))
        ])
        self.t_msk = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_size, img_size))
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, i):
        img = Image.open(self.image_paths[i])
        msk = Image.open(self.mask_paths[i])

        img = np.array(self.t_img(img), dtype=np.float32)  # H,W
        msk = np.array(self.t_msk(msk), dtype=np.uint8)
        msk = (msk > 127).astype(np.float32)

        img = torch.from_numpy(img).unsqueeze(0)           # 1,H,W
        msk = torch.from_numpy(msk).unsqueeze(0)           # 1,H,W
        return img, msk

def build_pairs(images_dir: Path, masks_dir: Path, exts=(".jpg",".jpeg",".png",".bmp"), mask_ext=".tif"):
    imgs = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in exts])
    mask_paths = []
    img_paths = []
    for p in imgs:
        m = masks_dir / (p.stem + mask_ext)
        if m.exists():
            img_paths.append(p)
            mask_paths.append(m)
    return img_paths, mask_paths
