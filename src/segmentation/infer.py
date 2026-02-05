from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import cv2

from thesis_cvm.segmentation.model import AttentionUNet

def infer_folder(
    images_dir: Path,
    weights_path: Path,
    out_dir: Path,
    img_size: int = 512,
    threshold: float = 0.5,
    device: str = "cuda",
    exts=(".jpg", ".jpeg", ".png", ".bmp"),
):
    device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    t_img = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size))
    ])

    model = AttentionUNet().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)

    img_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in exts])
    if len(img_paths) == 0:
        raise FileNotFoundError(f"No images found in {images_dir} with exts={exts}")

    with torch.no_grad():
        for p in img_paths:
            img = Image.open(p)
            img_r = np.array(t_img(img), dtype=np.float32)  # H,W
            x = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).to(device)  # 1,1,H,W

            logits = model(x)
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
            mask = (probs >= threshold).astype(np.uint8) * 255

            out_path = out_dir / f"{p.stem}_predmask.png"
            cv2.imwrite(str(out_path), mask)

    print(f"Saved predicted masks to: {out_dir}")

if __name__ == "__main__":
    infer_folder(
        images_dir=Path("data/raw/lcr_data/Images"),
        weights_path=Path("results/models/attention_unet.pth"),
        out_dir=Path("results/segmentation/pred_masks"),
        img_size=512,
        threshold=0.5
    )
