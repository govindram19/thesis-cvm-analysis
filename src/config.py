from dataclasses import dataclass
from pathlib import Path

@dataclass
class Paths:
    # Expected layout (NOT included in repo):
    # data/raw/lcr_data/Images
    # data/raw/lcr_data/Masks
    # data/raw/lcr_data/labels_images.csv (or similar)
    root: Path = Path("data/raw/lcr_data")
    images_dir: Path = root / "Images"
    masks_dir: Path = root / "Masks"
    labels_csv: Path = root / "labels_images.csv"  # adjust to your filename

@dataclass
class SegmentationConfig:
    img_size: int = 512
    batch_size: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-5
    epochs: int = 50
    threshold: float = 0.5
    num_workers: int = 2
    seed: int = 42
    device: str = "cuda"  # "cuda" or "cpu"

@dataclass
class PatchConfig:
    patch_size: int = 224
    pad: int = 5
    min_area: int = 50  # min component area to treat as vertebra

@dataclass
class ClassifierConfig:
    # Dual-branch CNN
    patch_size: int = 128
    batch_size: int = 16
    lr: float = 1e-4
    epochs: int = 50
    num_classes: int = 6
    seed: int = 42
