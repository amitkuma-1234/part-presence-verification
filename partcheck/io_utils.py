"""Loading images / masks / part tables and cleaning the CAD stencil mask."""
import json
import numpy as np
import cv2
from PIL import Image


def load_rgb(path):
    """RGB uint8. Alpha is ignored on purpose (edited test images carry soft alpha
    from a paint tool; the RGB under it is what a camera would have produced)."""
    im = Image.open(path)
    arr = np.array(im.convert("RGBA"))
    rgb, alpha = arr[..., :3].copy(), arr[..., 3]
    bad = (alpha < 255).astype(np.uint8)
    if bad.any():                       # a few transparent pixels (RGB=0): inpaint them
        rgb = cv2.inpaint(rgb, cv2.dilate(bad, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)
    return rgb


def load_parts_json(path):
    """-> {stencil_value: name}. Accepts the {'<mask>.bmp': [ {...}, ... ]} layout."""
    with open(path) as f:
        data = json.load(f)
    entries = next(iter(data.values())) if isinstance(data, dict) else data
    return {int(e["StencilValue"]): e["Name"] for e in entries}


def load_mask(path, target_hw):
    """Stencil ids as uint8 (R channel of the BMP), nearest-neighbour resized to the image."""
    m = np.array(Image.open(path))
    m = m[..., 0] if m.ndim == 3 else m
    h, w = target_hw
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m


def clean_mask(raw, names, min_comp_frac=0.0000, min_comp_px=1500):
    """Remove anti-aliasing leakage from the stencil mask.

    The raw mask contains stray pixels on the border between two labels (a pixel between
    label 0 and label 10 can become 3..9). We keep only connected components that are big
    enough to be a real part; everything else is dropped.  Returns (clean_label_image, info)
    where info[id] = dict(raw_px, clean_px, status) and status is 'visible' | 'noise_only' | 'absent_from_mask'.
    """
    h, w = raw.shape
    scale2 = (h * w) / (3024 * 4032.0)       # thresholds are defined at the 4032x3024 reference size
    thr = max(40, int(min_comp_px * scale2))
    out = np.zeros_like(raw)
    info = {}
    for v, name in names.items():
        b = (raw == v).astype(np.uint8)
        raw_px = int(b.sum())
        if raw_px == 0:
            info[v] = dict(name=name, raw_px=0, clean_px=0, status="absent_from_mask")
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= thr]
        for i in keep:
            out[lab == i] = v
        clean_px = int((out == v).sum())
        info[v] = dict(name=name, raw_px=raw_px, clean_px=clean_px,
                       status="visible" if clean_px else "noise_only")
    return out, info


def part_geometry(label_img, v):
    ys, xs = np.where(label_img == v)
    if len(xs) == 0:
        return None
    return dict(x0=int(xs.min()), y0=int(ys.min()), x1=int(xs.max()), y1=int(ys.max()),
                cx=float(xs.mean()), cy=float(ys.mean()), area=int(len(xs)))
