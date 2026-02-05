from dataclasses import dataclass
import numpy as np
import cv2
from skimage.measure import label as cc_label, regionprops

@dataclass
class ExtractConfig:
    pad: int = 5
    patch_size: int = 224
    min_area: int = 50

def pad_bbox(minr, minc, maxr, maxc, pad, shape):
    return (
        max(0, minr - pad),
        max(0, minc - pad),
        min(shape[0], maxr + pad),
        min(shape[1], maxc + pad)
    )

def extract_top_two_components(mask_bin: np.ndarray, cfg: ExtractConfig):
    """
    mask_bin: HxW (0/1)
    returns: list of two regionprops sorted by top-edge, or None if <2 components
    """
    comps = cc_label(mask_bin.astype(np.uint8))
    props = [r for r in regionprops(comps) if r.area > cfg.min_area]
    if len(props) < 2:
        return None
    props = sorted(props, key=lambda r: r.bbox[0])
    return props[:2]

def extract_c3_c4_patches(image: np.ndarray, mask_bin: np.ndarray, cfg: ExtractConfig):
    """
    image: HxW float or uint8
    mask_bin: HxW binary
    returns: (c3_patch, c4_patch) each patch_size x patch_size
    """
    props = extract_top_two_components(mask_bin, cfg)
    if props is None:
        return None

    patches = []
    for r in props:
        minr, minc, maxr, maxc = pad_bbox(*r.bbox, cfg.pad, image.shape)
        patch = image[minr:maxr, minc:maxc]
        patch = cv2.resize(patch, (cfg.patch_size, cfg.patch_size), interpolation=cv2.INTER_AREA)
        patches.append(patch)
    return patches[0], patches[1]
