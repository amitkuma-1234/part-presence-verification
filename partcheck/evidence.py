"""Evidence extraction for one (real image, cleaned CAD mask) pair.

Three independent pieces of evidence per part - none of them compares CAD colours with real colours:

  1. STRUCTURE  (oriented contour test)   Does the real image contain edges that run along the
                                          part's CAD outline?  Score = mean of |grad| * cos(2*(theta - normal))
                                          along the outline (best over a small search window).
                                          It is converted to a z-score against a NULL distribution obtained by
                                          sliding the very same outline over plain, hardware-free box paint.
  2. APPEARANCE (non-paint fraction)       Fraction of the part interior whose Lab colour is NOT explained by
                                          the box paint model estimated from this very image (self-referenced,
                                          so lighting / camera / white-balance cancel out).
  3. PEER DEVIATION                        How far the part's descriptor is from the other parts of the same
                                          family (e.g. 5 identical bolt heads) in the same photo.
"""
import numpy as np
import cv2
from sklearn.covariance import MinCovDet

WORK_SCALE = 0.5      # all heavy work is done on a half-resolution copy
SHIFT_R = 10          # +-px search window (at work scale) for residual misalignment
N_NULL = 400          # null placements per part


# ------------------------------------------------------------------ image prep
def prep(rgb, scale=WORK_SCALE):
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.minimum(np.hypot(gx, gy), 80.0)
    th = np.arctan2(gy, gx)
    return dict(rgb=small, lab=lab, mag=mag,
                mc=(mag * np.cos(2 * th)).astype(np.float32),
                ms=(mag * np.sin(2 * th)).astype(np.float32))


def down_labels(label_img, scale=WORK_SCALE):
    return cv2.resize(label_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


# ------------------------------------------------------------------ paint model
def paint_model(P, labels, ids_hw, surf_ids):
    """Robust Gaussian model of the box paint in Lab, from box-only pixels on the hardware rows."""
    box = np.isin(labels, surf_ids)          # big plain surfaces: box (and e.g. a cover plate)
    other = (labels > 0) & ~box              # everything else is hardware
    near_hw = cv2.dilate(other.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    free = box & ~near_hw
    free = cv2.erode(free.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ys, xs = np.where(free)
    if len(ys) == 0:
        raise RuntimeError("no free box surface found in the mask")
    # keep the rows covered by the bolt sites -> the flat front face, not the inner wall
    hw = np.isin(labels, ids_hw)
    if hw.any():
        hy = np.where(hw)[0]
        sel = (ys >= hy.min() - 10) & (ys <= hy.max() + 10)
        if sel.sum() > 2000:
            ys, xs = ys[sel], xs[sel]
    rng = np.random.RandomState(0)
    idx = rng.choice(len(ys), min(6000, len(ys)), replace=False)
    X = P["lab"][ys[idx], xs[idx]]
    mcd = MinCovDet(random_state=0, support_fraction=0.8).fit(X)
    d2 = mcd.mahalanobis(X)
    return dict(mcd=mcd, thr=float(np.percentile(d2, 99)), mu_grad=float(P["mag"][ys[idx], xs[idx]].mean()),
                free=free, surf_ids=list(surf_ids))


def nonpaint_fraction(P, pm, region):
    ys, xs = np.where(region)
    if len(ys) == 0:
        return float("nan")
    d2 = pm["mcd"].mahalanobis(P["lab"][ys, xs])
    return float((d2 > pm["thr"]).mean())


# ------------------------------------------------------------------ oriented contour test
def _contour_kernel(mask_crop):
    b = mask_crop.astype(np.float32)
    bb = cv2.GaussianBlur(b, (0, 0), 1.0)
    gx = cv2.Sobel(bb, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(bb, cv2.CV_32F, 0, 1, ksize=3)
    ring = (cv2.dilate(mask_crop.astype(np.uint8), np.ones((3, 3), np.uint8)) -
            cv2.erode(mask_crop.astype(np.uint8), np.ones((3, 3), np.uint8))) > 0
    n = np.arctan2(gy, gx)
    Kc = np.where(ring, np.cos(2 * n), 0).astype(np.float32)
    Ks = np.where(ring, np.sin(2 * n), 0).astype(np.float32)
    return Kc, Ks, int(ring.sum()), ring


def contour_test(P, labels, v, pm, rng, R=SHIFT_R):
    ys, xs = np.where(labels == v)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = 3
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = min(labels.shape[1] - 1, x1 + pad), min(labels.shape[0] - 1, y1 + pad)
    crop = (labels[Y0:Y1 + 1, X0:X1 + 1] == v)
    Kc, Ks, N, ring = _contour_kernel(crop)
    if N < 8:
        return None
    resp = (cv2.matchTemplate(P["mc"], Kc, cv2.TM_CCORR) +
            cv2.matchTemplate(P["ms"], Ks, cv2.TM_CCORR)) / N          # (H-h+1, W-w+1)
    k = np.ones((2 * R + 1, 2 * R + 1), np.uint8)
    rmax = cv2.dilate(resp, k)                                        # max over +-R window
    H, W = resp.shape
    oy, ox = Y0, X0
    if oy >= H or ox >= W:
        return None
    wy0, wy1, wx0, wx1 = max(0, oy - R), min(H, oy + R + 1), max(0, ox - R), min(W, ox + R + 1)
    win = resp[wy0:wy1, wx0:wx1]
    iy, ix = np.unravel_index(np.argmax(win), win.shape)
    obs = float(win[iy, ix])
    shift = (int(wx0 + ix - ox), int(wy0 + iy - oy))

    # ---- null: same outline on plain box paint (or, for huge parts, anywhere far from the nominal spot)
    foot = cv2.dilate(crop.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
    boxonly = np.isin(labels, pm["surf_ids"]).astype(np.float32)
    cand = None
    if foot.sum() < 0.05 * boxonly.sum():
        inside = cv2.matchTemplate(boxonly, foot, cv2.TM_CCORR)
        cand = np.argwhere(inside >= foot.sum() - 0.5)
    if cand is None or len(cand) < 60:
        yy, xx = np.mgrid[0:H, 0:W]
        far = (np.abs(yy - oy) > 4 * R) | (np.abs(xx - ox) > 4 * R)
        cand = np.argwhere(far)
        null_kind = "background"
    else:
        null_kind = "box_paint"
    if len(cand) == 0:
        return None
    pick = cand[rng.choice(len(cand), min(N_NULL, len(cand)), replace=False)]
    null = rmax[pick[:, 0], pick[:, 1]]
    mu, sd = float(null.mean()), float(null.std() + 1e-6)
    return dict(edge_obs=obs, edge_null_mu=mu, edge_null_sd=sd, edge_z=(obs - mu) / sd,
                shift_xy=(int(round(shift[0] / WORK_SCALE)), int(round(shift[1] / WORK_SCALE))),
                null_kind=null_kind, contour_px=N)


# ------------------------------------------------------------------ appearance descriptors
def descriptor(P, region):
    ys, xs = np.where(region)
    if len(ys) == 0:
        return None
    L = P["lab"][ys, xs]
    return np.array([L[:, 0].mean(), L[:, 1].mean(), L[:, 2].mean(), L[:, 0].std(),
                     np.percentile(L[:, 0], 90), P["mag"][ys, xs].mean()], np.float32)


def peer_deviation(desc, family):
    """robust distance of each descriptor to the median of its family (needs >=3 members)."""
    out = {}
    ids = [i for i in family if desc.get(i) is not None]
    if len(ids) < 3:
        return {i: float("nan") for i in family}
    D = np.stack([desc[i] for i in ids])
    med = np.median(D, 0)
    scale = np.maximum(1.4826 * np.median(np.abs(D - med), 0), np.array([4, 2, 2, 4, 6, 2], np.float32))
    for i, d in zip(ids, D):
        out[i] = float(np.sqrt((((d - med) / scale) ** 2).mean()))
    return out


# ------------------------------------------------------------------ global alignment
def estimate_global_shift(P, labels, ids, pm, R=26, seed=0):
    """Robust global translation CAD->photo (work-scale px, returned in FULL-res px too).
    Uses the strongest outlines (large parts) and the median, so a missing/tampered part cannot drag it."""
    rng = np.random.RandomState(seed)
    sh = []
    for v in ids:
        r = contour_test(P, labels, v, pm, rng, R=R)
        if r is not None and r["edge_z"] > 6:
            sh.append(r["shift_xy"])
    if len(sh) < 2:
        return (0, 0)
    sh = np.array(sh, float)
    return (int(round(np.median(sh[:, 0]))), int(round(np.median(sh[:, 1]))))


def shift_labels(labels, shift_full_xy, scale=WORK_SCALE):
    dx, dy = shift_full_xy[0] * scale, shift_full_xy[1] * scale
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(labels, M, (labels.shape[1], labels.shape[0]),
                          flags=cv2.INTER_NEAREST, borderValue=0)


# ------------------------------------------------------------------ local self-reference
def local_paint_ring(labels, v, surf_ids, radius=90):
    """Box-paint pixels surrounding part v (excluding any other hardware) - its own local reference."""
    part = (labels == v).astype(np.uint8)
    big = cv2.dilate(part, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
    surf = np.isin(labels, surf_ids)
    ring = (big > 0) & surf
    other = ((labels > 0) & ~surf).astype(np.uint8)
    ring &= cv2.dilate(other, np.ones((7, 7), np.uint8)) == 0
    return ring


def appearance_vs_paint(P, region, ring):
    """texture_ratio: interior mean|grad| / local paint mean|grad|;  dL: brightness gap in robust sigmas."""
    ys, xs = np.where(region)
    ry, rx = np.where(ring)
    if len(ys) == 0 or len(ry) < 300:
        return dict(texture_ratio=float("nan"), dL=float("nan"), ring_px=int(len(ry)))
    Lp = P["lab"][ry, rx, 0]
    med = float(np.median(Lp))
    sig = max(1.4826 * float(np.median(np.abs(Lp - med))), 3.0)
    tex_p = float(P["mag"][ry, rx].mean()) + 1e-3
    return dict(texture_ratio=float(P["mag"][ys, xs].mean() / tex_p),
                dL=float((P["lab"][ys, xs, 0].mean() - med) / sig), ring_px=int(len(ry)))


# ------------------------------------------------------------------ outline coverage
def coverage_test(P, labels, v, shift_work_xy, tau=6.0, tol=2, nsec=8):
    # tau is expressed in gradient units; the caller passes 1.1 x (mean gradient of plain paint in THIS photo)
    # so the test is invariant to exposure / contrast.
    """Fraction of the CAD outline that is backed by a *coherently oriented* edge (+-tol px), overall and
    per angular sector.  A real hex head / washer is edge-backed all the way round; a scribble or a patch
    produces edges only here and there."""
    ys, xs = np.where(labels == v)
    if len(xs) == 0:
        return None
    sx, sy = shift_work_xy
    mask = (labels == v)
    b = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) -
            cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))) > 0
    ry, rx = np.where(ring)
    n2 = 2 * np.arctan2(gy[ry, rx], gx[ry, rx])
    H, W = mask.shape
    best = np.full(len(ry), -1e9, np.float32)
    for dy in range(-tol, tol + 1):
        for dx in range(-tol, tol + 1):
            yy = np.clip(ry + sy + dy, 0, H - 1)
            xx = np.clip(rx + sx + dx, 0, W - 1)
            val = P["mc"][yy, xx] * np.cos(n2) + P["ms"][yy, xx] * np.sin(n2)
            best = np.maximum(best, val)
    ok = best > tau
    cy, cx = ys.mean(), xs.mean()
    ang = (np.arctan2(ry - cy, rx - cx) + np.pi) / (2 * np.pi)
    sec = np.minimum((ang * nsec).astype(int), nsec - 1)
    sec_cov = [float(ok[sec == k].mean()) if (sec == k).any() else float("nan") for k in range(nsec)]
    return dict(cov=float(ok.mean()), cov_min=float(np.nanmin(sec_cov)), sec_cov=sec_cov)
