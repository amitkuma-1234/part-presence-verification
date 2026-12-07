"""Drawing: green = present, red = absent (filled), on both the CAD render and the real photo."""
import numpy as np
import cv2

GREEN, RED, GREY = (46, 160, 90), (214, 45, 45), (150, 150, 150)


def shift_full(lab, g):
    M = np.float32([[1, 0, g[0]], [0, 1, g[1]]])
    return cv2.warpAffine(lab, M, (lab.shape[1], lab.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)


def _label(img, text, org, color, scale):
    f = cv2.FONT_HERSHEY_SIMPLEX
    t = max(1, int(round(scale * 2)))
    (w, h), b = cv2.getTextSize(text, f, scale, t)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + b), (255, 255, 255), -1)
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + b), color, 2)
    cv2.putText(img, text, (x, y), f, scale, color, t, cv2.LINE_AA)


def draw_overlay(img, lab, rows, crop, out_w, show_labels=True):
    """img: RGB full-res.  lab: full-res cleaned labels aligned to img.  rows: result rows.
    Returns the cropped + resized overlay."""
    x0, y0, x1, y1 = crop
    im = img[y0:y1, x0:x1].copy()
    lb = lab[y0:y1, x0:x1]
    s = out_w / im.shape[1]
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lb = cv2.resize(lb, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    fill = im.copy()
    notes = []
    for r in rows:
        if r["status"] == "NOT_VERIFIABLE" or (r.get("is_box") and r["status"] == "PRESENT"):
            continue
        m = (lb == r["id"]).astype(np.uint8)
        if m.sum() == 0:
            continue
        col = GREEN if r["status"] == "PRESENT" else RED
        if r["status"] == "ABSENT":
            fill[m > 0] = col
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(fill, cs, -1, col, 3 if r["status"] == "PRESENT" else 4)
        ys, xs = np.where(m > 0)
        notes.append((r, int(xs.mean()), int(ys.min())))
    out = cv2.addWeighted(fill, 0.55, im, 0.45, 0) if any(r["status"] == "ABSENT" for r in rows) else fill
    # keep present contours crisp
    for r in rows:
        if r["status"] == "PRESENT" and not r.get("is_box"):
            m = (lb == r["id"]).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cs, -1, GREEN, 3)
    if show_labels:
        for r, cx, top in notes:
            if r["status"] == "ABSENT":
                _label(out, "ABSENT " + r["short"], (max(6, cx - 70), max(24, top - 8)), RED, 0.55)
    return out


def banner(img, text, color):
    h = 34
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], h), color, -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def side_by_side(cad_ov, real_ov, summary):
    a = banner(cad_ov, "CAD  (green = also in real, red = missing in real)", (60, 60, 60))
    b = banner(real_ov, "REAL  " + summary, (60, 60, 60))
    h = max(a.shape[0], b.shape[0])
    pad = lambda x: cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return np.hstack([pad(a), pad(b)])
