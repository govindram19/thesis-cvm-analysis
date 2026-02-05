from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from thesis_cvm.classification.dual_branch_cnn import DualBranchCNN
from thesis_cvm.classification.dataset import PatchPairDataset

def eval_classifier_from_npz(
    test_npz: Path,
    weights_path: Path,
    out_report: Path,
    out_cm: Path,
    batch_size: int = 32,
    device: str = "cuda",
):
    device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    te = np.load(test_npz)
    ds_te = PatchPairDataset(te["c3"], te["c4"], te["y"], out_size=128)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=2)

    model = DualBranchCNN(num_classes=6).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for c3, c4, y in dl_te:
            c3, c4 = c3.to(device), c4.to(device)
            logits = model(c3, c4)
            pred = logits.argmax(1).cpu().numpy()
            y_pred.extend(pred.tolist())
            y_true.extend(y.numpy().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    report = classification_report(
        y_true, y_pred,
        labels=[0,1,2,3,4,5],
        target_names=[f"CS{i}" for i in range(1,7)],
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0,1,2,3,4,5])

    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_cm.parent.mkdir(parents=True, exist_ok=True)

    out_report.write_text(report, encoding="utf-8")
    np.savetxt(out_cm, cm, fmt="%d", delimiter=",")

    print(report)
    print(f"Saved report to: {out_report}")
    print(f"Saved confusion matrix CSV to: {out_cm}")

if __name__ == "__main__":
    eval_classifier_from_npz(
        test_npz=Path("data/processed/patch_pairs_test.npz"),
        weights_path=Path("results/models/dual_branch_cnn.pth"),
        out_report=Path("results/classification/dual_branch_report.txt"),
        out_cm=Path("results/classification/dual_branch_confusion_matrix.csv"),
    )
