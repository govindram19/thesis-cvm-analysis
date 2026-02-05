from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from thesis_cvm.segmentation.model import AttentionUNet
from thesis_cvm.segmentation.dataset import SegmentationDataset, build_pairs
from thesis_cvm.segmentation.metrics import dice_coeff_from_logits, iou_from_logits
from thesis_cvm.utils.seed import seed_everything

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    def forward(self, probs, targets):
        inter = (probs * targets).sum(dim=(1,2,3))
        union = probs.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
        dice = (2*inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.7):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
    def forward(self, logits, targets):
        b = self.bce(logits, targets)
        d = self.dice(torch.sigmoid(logits), targets)
        return self.alpha * b + self.beta * d

def train_segmentation(images_dir: Path, masks_dir: Path, out_weights: Path,
                       img_size=512, batch_size=4, epochs=50, lr=1e-4, weight_decay=1e-5,
                       device="cuda", seed=42):
    seed_everything(seed)
    device = torch.device(device if torch.cuda.is_available() and device=="cuda" else "cpu")

    img_paths, msk_paths = build_pairs(images_dir, masks_dir)
    # simple split (document in README that you used random split)
    n = len(img_paths)
    split = int(0.8 * n)
    tr_img, te_img = img_paths[:split], img_paths[split:]
    tr_msk, te_msk = msk_paths[:split], msk_paths[split:]

    ds_tr = SegmentationDataset(tr_img, tr_msk, img_size=img_size)
    ds_te = SegmentationDataset(te_img, te_msk, img_size=img_size)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=2)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=2)

    model = AttentionUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = CombinedLoss().to(device)

    for epoch in range(1, epochs+1):
        model.train()
        tr_loss = 0.0
        for x,y in tqdm(dl_tr, desc=f"Epoch {epoch}/{epochs} [Train]"):
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * x.size(0)
        tr_loss /= len(ds_tr)

        model.eval()
        va_loss = 0.0
        va_dice = 0.0
        va_iou  = 0.0
        with torch.no_grad():
            for x,y in tqdm(dl_te, desc=f"Epoch {epoch}/{epochs} [Val]  "):
                x,y = x.to(device), y.to(device)
                logits = model(x)
                loss = crit(logits, y).item()
                va_loss += loss * x.size(0)
                va_dice += dice_coeff_from_logits(logits, y).mean().item() * x.size(0)
                va_iou  += iou_from_logits(logits, y).mean().item() * x.size(0)
        va_loss /= len(ds_te)
        va_dice /= len(ds_te)
        va_iou  /= len(ds_te)

        print(f"Epoch {epoch}: TrainLoss={tr_loss:.4f} ValLoss={va_loss:.4f} ValDice={va_dice:.4f} ValIoU={va_iou:.4f}")

    out_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_weights)
    print(f"Saved weights to: {out_weights}")

if __name__ == "__main__":
    # Example CLI-like defaults (adjust as needed)
    train_segmentation(
        images_dir=Path("data/raw/lcr_data/Images"),
        masks_dir=Path("data/raw/lcr_data/Masks"),
        out_weights=Path("results/models/attention_unet.pth"),
        epochs=50
    )
