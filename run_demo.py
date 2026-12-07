#!/usr/bin/env python3
"""Runs all provided cases, evaluates against the expected answers and builds the HTML report.
Env: DATA_DIR (folder with the uploads), ZIP_DIR (extracted TestCase2 folder)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from partcheck.pipeline import verify_case
from partcheck.report import build_report

UP = os.environ.get("DATA_DIR", "/mnt/user-data/uploads")
ZP = os.environ.get("ZIP_DIR", "/home/claude/zip/TestCase2")
OUT = os.environ.get("OUT_DIR", "results")
os.makedirs(OUT, exist_ok=True)
A = dict(mask=f"{UP}/1796444454089_Mask_00_00.bmp", js=f"{UP}/0000.json", cad=f"{UP}/1796444454089_FG_00.png",
         group="Front face (4 photos, 4032x3024)")
B = dict(mask=f"{ZP}/Mask_00_00.bmp", js=f"{ZP}/0000.json", cad=f"{ZP}/FG_00.png", group="Side face (TestCase2.zip, 2902x2176)")
cases = [  # tag, real photo, title, expected absent stencil ids (my reading of the photo), setup, reference photo
    ("BG_00", f"{UP}/1796444454089_BG_00.png", "Complete part (baseline)", [], A, None),
    ("TestImage", f"{UP}/1796444472837_BG_00_TestImage.png", "Top-right bolt + washer removed", [10, 24], A, f"{UP}/1796444454089_BG_00.png"),
    ("TestImage2", f"{UP}/1796444454089_BG_00_TestImage2.png", "Top-right bolt present, surrounding paint patched", [], A, f"{UP}/1796444454089_BG_00.png"),
    ("TestImage3", f"{UP}/1796444454089_BG_00_TestImage3.png", "Top-left bolt head scribbled over", [25], A, f"{UP}/1796444454089_BG_00.png"),
    ("TestCase2_BG_00", f"{ZP}/BG_00.png", "Other side of the box: the two upper bolts are not fitted", [30, 31], B, None),
]
results, ok, tot = [], 0, 0
for tag, real, title, exp, S, ref in cases:
    r = verify_case(real, S["mask"], S["js"], S["cad"], OUT, tag, reference_path=ref)
    got = sorted(p["id"] for p in r["parts"] if p["status"] == "ABSENT")
    r["title"], r["expected_absent"], r["got_absent"], r["group"] = title, exp, got, S["group"]
    for p in r["parts"]:
        if p["status"] != "NOT_VERIFIABLE":
            tot += 1
            ok += (p["status"] == "ABSENT") == (p["id"] in exp)
    print(f"   expected absent {exp} | got {got} | {'OK' if got == sorted(exp) else 'MISMATCH'}")
    results.append(r)
print(f"part-level agreement: {ok}/{tot}")
json.dump([dict(tag=r['tag'], expected=r['expected_absent'], got=r['got_absent']) for r in results], open(f"{OUT}/evaluation.json", "w"), indent=2)
build_report(results, OUT, os.path.join(OUT, "report.html"))
