from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from thesis_cvm.classification.dual_branch_cnn import DualBranchCNN
from thesis_cvm.classification.dataset import PatchPairDataset
from thesis_cvm.utils.seed import seed_everything

def train_classifier_from_npz(
    train_npz: Path,
    val_npz: Path,
    out_weights: Path,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-4,
    device: str = "cuda",
    seed: int = 42,
):
    seed_everything(seed)
    device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    tr = np.load(train_npz)
    va = np.load(val_npz)

    # expected keys: c3, c4, y (y in 0..5)
    ds_tr = PatchPairDataset(tr["c3"], tr["c4"], tr["y"], out_size=128)
    ds_va = PatchPairDataset(va["c3"], va["c4"], va["y"], out_size=128)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=2)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=2)

    model = DualBranchCNN(num_classes=6).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    best_val = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for c3, c4, y in tqdm(dl_tr, desc=f"Epoch {epoch}/{epochs} [Train]"):
            c3, c4, y = c3.to(device), c4.to(device), y.to(device)
            opt.zero_grad()
            logits = model(c3, c4)
            loss = crit(logits, y)
            loss.backward()
            opt.step()

            tr_loss += loss.item() * y.size(0)
            tr_correct += (logits.argmax(1) == y).sum().item()
            tr_total += y.size(0)

        tr_loss /= tr_total
        tr_acc = tr_correct / tr_total

        model.eval()
        va_correct = 0
        va_total = 0
        with torch.no_grad():
            for c3, c4, y in tqdm(dl_va, desc=f"Epoch {epoch}/{epochs} [Val]  "):
                c3, c4, y = c3.to(device), c4.to(device), y.to(device)
                logits = model(c3, c4)
                va_correct += (logits.argmax(1) == y).sum().item()
                va_total += y.size(0)

        va_acc = va_correct / va_total
        print(f"Epoch {epoch}: TrainLoss={tr_loss:.4f} TrainAcc={tr_acc:.3f} ValAcc={va_acc:.3f}")

        if va_acc > best_val:
            best_val = va_acc
            out_weights.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out_weights)
            print(f"Saved best model to: {out_weights} (ValAcc={best_val:.3f})")

if __name__ == "__main__":
    train_classifier_from_npz(
        train_npz=Path("data/processed/patch_pairs_train.npz"),
        val_npz=Path("data/processed/patch_pairs_val.npz"),
        out_weights=Path("results/models/dual_branch_cnn.pth"),
        epochs=30
    )
