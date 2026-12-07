#!/usr/bin/env python3
"""Generalisation check (no hardcoding): erase each bolt site of the complete photo in turn with
synthetic paint, optionally with a global brightness change and a pixel shift, and see whether
exactly that site is reported absent."""
import os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from partcheck import io_utils as io
from partcheck.pipeline import verify_case

UP = os.environ.get("DATA_DIR", "/mnt/user-data/uploads")
OUT = "results/stress"; os.makedirs(OUT, exist_ok=True)
img = io.load_rgb(f"{UP}/1796444454089_BG_00.png")
names = io.load_parts_json(f"{UP}/0000.json")
raw = io.load_mask(f"{UP}/1796444454089_Mask_00_00.bmp", img.shape[:2])
sites = {6: 26, 7: 25, 8: 22, 9: 23, 10: 24}          # washer id -> head id
rng = np.random.RandomState(1)
hits = tot = 0
for variant in os.environ.get("VARIANTS", "plain,dark+shift").split(","):
    for w, hd in sites.items():
        im = img.copy()
        site = cv2.dilate(((raw == w) | (raw == hd)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        ys, xs = np.where(site)
        patch = im[ys.min() - 140: ys.min() - 20, xs.min(): xs.min() + 100]   # paint just above the site
        base = np.median(patch.reshape(-1, 3), 0)
        im[site] = np.clip(base + rng.normal(0, 2.0, (site.sum(), 3)), 0, 255).astype(np.uint8)
        im = cv2.GaussianBlur(im, (0, 0), 1.0) if False else im
        if variant != "plain":
            im = np.clip(im.astype(np.float32) * 0.8 + 4, 0, 255).astype(np.uint8)
            im = np.roll(np.roll(im, 9, 0), -7, 1)
        p = f"{OUT}/tmp.png"; cv2.imwrite(p, cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        r = verify_case(p, f"{UP}/1796444454089_Mask_00_00.bmp", f"{UP}/0000.json", f"{UP}/1796444454089_FG_00.png", OUT, "tmp", quiet=True)
        got = sorted(x["id"] for x in r["parts"] if x["status"] == "ABSENT")
        ok = got == sorted([w, hd]); hits += ok; tot += 1
        print(f"{variant:11s} erased site washer {w}/head {hd}: absent={got} {'OK' if ok else 'FAIL'}")
print(f"stress test: {hits}/{tot} correct")
