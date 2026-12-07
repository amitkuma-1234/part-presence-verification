"""End-to-end: (real photo, CAD render, stencil mask, part json) -> per-part Present/Absent."""
import os, re, json, csv
import numpy as np
import cv2
from . import io_utils as io, evidence as ev, viz
from .decide import Config, decide, reason_text

NOT_VIS_TEXT = {
    "absent_from_mask": "0 pixels in the CAD mask - not rendered from this camera view (hidden)",
    "noise_only": "only stray anti-aliasing pixels in the CAD mask - occluded / sub-pixel in this view",
}


def short_name(n):
    n = re.sub(r"hex nut style 1 gradeab_iso-7_BRep_1\.", "hex_head_", n)
    return n


def zone_of(g, wb):
    """human readable location of a part from its centroid, relative to the bolt-site bounding box."""
    x0, y0, x1, y1 = wb
    cx, cy = g["cx"], g["cy"]
    if cy < y0 - 60:
        return "inner wall"
    if cx < x0 - 30:
        return "left edge"
    rx, ry = (cx - x0) / max(1, x1 - x0), (cy - y0) / max(1, y1 - y0)
    v = "top" if ry < 0.33 else "bottom" if ry > 0.66 else "middle"
    h = "left" if rx < 0.33 else "right" if rx > 0.66 else "center"
    return f"{v}-{h}"


def verify_case(real_path, mask_path, json_path, cad_path, out_dir, tag, reference_path=None, cfg=None, quiet=False):
    cfg = cfg or Config()
    os.makedirs(out_dir, exist_ok=True)
    log = (lambda *a: None) if quiet else print
    rgb = io.load_rgb(real_path)
    H, W = rgb.shape[:2]
    cad = io.load_rgb(cad_path)
    if cad.shape[:2] != (H, W):
        cad = cv2.resize(cad, (W, H), interpolation=cv2.INTER_AREA)
    names = io.load_parts_json(json_path)
    raw = io.load_mask(mask_path, (H, W))
    lab, info = io.clean_mask(raw, names, min_comp_px=cfg.min_comp_px)
    vis = [v for v, i in info.items() if i["status"] == "visible"]
    # generic roles (no hard-coded ids): the biggest part is the box; any other big plain plate is a surface too
    box_id = max(vis, key=lambda v: info[v]["clean_px"])
    surf_ids = [v for v in vis if info[v]["clean_px"] >= 0.15 * info[box_id]["clean_px"]]
    hw = [v for v in vis if v not in surf_ids]

    # ---- evidence ------------------------------------------------------------------------
    P = ev.prep(rgb)
    L0 = ev.down_labels(lab)
    pm0 = ev.paint_model(P, L0, hw, surf_ids)
    anchors = [v for v in vis if info[v]["clean_px"] >= 10000]
    g = ev.estimate_global_shift(P, L0, anchors, pm0)
    L = ev.shift_labels(L0, g)
    pm = ev.paint_model(P, L, hw, surf_ids)
    ref = None
    if reference_path:
        ref = ev.prep(io.load_rgb(reference_path))
    rng = np.random.RandomState(0)

    geoms = {v: io.part_geometry(lab, v) for v in vis}
    wg = [geoms[v] for v in hw if info[v]["clean_px"] >= 10000] or [geoms[box_id]]
    wb = (min(a["x0"] for a in wg), min(a["y0"] for a in wg), max(a["x1"] for a in wg), max(a["y1"] for a in wg))

    rows = []
    for v in sorted(names):
        base = dict(id=v, name=names[v], short=short_name(names[v]), raw_px=info[v]["raw_px"],
                    clean_px=info[v]["clean_px"])
        if v not in vis:
            rows.append(dict(base, status="NOT_VERIFIABLE", score=None, zone="-", reason=NOT_VIS_TEXT[info[v]["status"]]))
            continue
        ct = ev.contour_test(P, L, v, pm, rng, R=cfg.shift_r)
        sw = (int(ct["shift_xy"][0] * ev.WORK_SCALE), int(ct["shift_xy"][1] * ev.WORK_SCALE))
        cv_ = ev.coverage_test(P, L, v, sw, tau=1.1 * pm["mu_grad"])
        reg = cv2.erode((L == v).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ap = ev.appearance_vs_paint(P, reg, ev.local_paint_ring(L, v, surf_ids)) if v not in surf_ids else dict(texture_ratio=float("nan"), dL=float("nan"))
        score, weakest, parts = decide(cv_["cov"], ct["edge_z"], ap["texture_ratio"], cfg)
        status = "PRESENT" if score >= cfg.present_at else "ABSENT"
        row = dict(base, is_box=(v == box_id), status=status, score=round(score, 3), zone="large surface" if v in surf_ids else zone_of(geoms[v], wb),
                   outline_coverage=round(cv_["cov"], 3), min_sector_coverage=round(cv_["cov_min"], 3),
                   edge_z=round(ct["edge_z"], 2), texture_ratio=None if ap["texture_ratio"] != ap["texture_ratio"] else round(ap["texture_ratio"], 2),
                   residual_offset_px=list(ct["shift_xy"]), null=ct["null_kind"],
                   reason=reason_text(status, cv_["cov"], ct["edge_z"], ap["texture_ratio"] if ap["texture_ratio"] == ap["texture_ratio"] else 0.0, weakest, score))
        if ref is not None:
            d = np.abs(P["lab"][..., 0] - ref["lab"][..., 0])
            d = cv2.GaussianBlur(d, (0, 0), 2)
            row["change_vs_reference"] = round(float((d[reg] > 20).mean()), 3)
        rows.append(row)

    # ---- visualisation ---------------------------------------------------------------------
    bx = np.where(lab == box_id)
    m = 90
    crop = (max(0, bx[1].min() - m), max(0, bx[0].min() - m), min(W, bx[1].max() + m), min(H, bx[0].max() + m))
    lab_real = viz.shift_full(lab, g)
    real_ov = viz.draw_overlay(rgb, lab_real, rows, crop, 1100)
    cad_rows = rows
    cad_ov = viz.draw_overlay(cad, lab, cad_rows, crop, 1100)
    n_abs = sum(r["status"] == "ABSENT" for r in rows)
    n_pre = sum(r["status"] == "PRESENT" for r in rows)
    summ = f"{n_pre} present / {n_abs} absent"
    panel = viz.side_by_side(cad_ov, real_ov, summ)
    cv2.imwrite(os.path.join(out_dir, f"{tag}_panel.jpg"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(os.path.join(out_dir, f"{tag}_real_overlay.png"), cv2.cvtColor(real_ov, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(out_dir, f"{tag}_cad_overlay.png"), cv2.cvtColor(cad_ov, cv2.COLOR_RGB2BGR))

    result = dict(tag=tag, box_id=box_id, surface_ids=surf_ids, real_image=os.path.basename(real_path), global_shift_px=list(g), parts=rows,
                  counts=dict(present=n_pre, absent=n_abs, not_verifiable=sum(r["status"] == "NOT_VERIFIABLE" for r in rows)))
    with open(os.path.join(out_dir, f"{tag}_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    keys = ["id", "name", "zone", "status", "score", "outline_coverage", "edge_z", "texture_ratio", "residual_offset_px", "reason"]
    with open(os.path.join(out_dir, f"{tag}_result.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log(f"[{tag}] present={n_pre} absent={n_abs} not_verifiable={result['counts']['not_verifiable']}  "
        f"absent ids={[r['id'] for r in rows if r['status']=='ABSENT']}")
    return result
