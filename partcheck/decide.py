"""Turn the raw evidence into a calibrated Present / Absent decision with a confidence."""
from dataclasses import dataclass
import math


@dataclass
class Config:
    # --- decision thresholds (calibrated on the provided photos, see README) -----------------
    cov_mid: float = 0.79        # outline coverage at which p=0.5   (present: >=0.84 ; scribble 0.74 ; removed: <=0.27)
    cov_scale: float = 0.025
    z_mid: float = 3.0           # contour z-score vs. paint null        (present: >=3.8 ; removed: <=0.3)
    z_scale: float = 1.0
    tex_mid: float = 0.8         # interior texture / local paint texture (present: >=1.4 ; removed: ~0.03)
    tex_scale: float = 0.3
    present_at: float = 0.5
    # --- visibility ------------------------------------------------------------------------
    min_comp_px: int = 1500      # a part must have one solid blob this big (at 4032x3024) in the cleaned mask
    shift_r: int = 10            # residual search window (work-scale px) after global alignment


def _sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def decide(cov, z, tex, cfg: Config):
    """Each evidence channel is mapped to a 0..1 'looks like a real part' probability; the part is
    only accepted when ALL channels agree (min), so a single spoofed cue (e.g. scribble edges)
    cannot make a missing part look present."""
    s_cov = _sig((cov - cfg.cov_mid) / cfg.cov_scale)
    s_z = _sig((z - cfg.z_mid) / cfg.z_scale)
    s_tex = 1.0 if tex != tex else _sig((tex - cfg.tex_mid) / cfg.tex_scale)   # NaN -> channel unavailable
    chans = [s_cov, s_z, s_tex]
    score = min(chans)
    weakest = ["outline coverage", "edge z-score", "texture"][chans.index(score)]
    return score, weakest, dict(s_cov=s_cov, s_z=s_z, s_tex=s_tex)


def reason_text(status, cov, z, tex, weakest, score):
    if status == "PRESENT":
        flag = " (low margin - check manually)" if score < 0.8 else ""
        return f"outline edge-backed {cov*100:.0f}% of its length, z={z:.1f}, texture x{tex:.1f}{flag}"
    return (f"CAD outline only {cov*100:.0f}% edge-backed (need >=~79%), z={z:.1f}, texture x{tex:.2f}"
            f" -> {weakest} fails")
