# Part presence verification (CAD mask vs. real photo)

Which parts of the CAD part list are present in the real photo? Present parts are drawn green, absent ones red, on both the CAD render and the photo. Parts the camera cannot see in this view are reported as *not verifiable*, never as absent.

## Run
```
pip install numpy opencv-python scipy scikit-learn pillow matplotlib
python verify_parts.py --real photo.png --cad FG_00.png --mask Mask_00_00.bmp --json 0000.json --out results
python run_demo.py        # the 4 provided photos + HTML report (set DATA_DIR to the folder with the uploads)
python stress_test.py     # synthetic bolt removal, with brightness change and shift
```
Outputs per photo: `<tag>_panel.jpg` (CAD and real overlay), `<tag>_result.json/csv`, and `results/report.html`.

## Method (training-free)
1. Clean the stencil mask: the BMP has stray anti-aliasing pixels on label borders; only solid blobs count as parts. About 8-14 of the 32 parts are verifiable in a given view; the rest are reported as not verifiable.
2. Align: robust global translation from the large outlines, then a small per-part search.
3. Evidence per part, never comparing CAD colour with photo colour:
   - outline coverage: share of the CAD outline backed by a coherently oriented edge
   - edge z-score against the same outline slid over bare box paint
   - interior texture against the surrounding paint in the same photo
4. A part is present only if all three agree (minimum rule).

## Results on the provided photos
Part-level agreement with my reading of the photos: 64/64 over 5 photos and 2 different views of the box.
- Front face, 4 photos (4032x3024): complete / top-right bolt removed / bolt present with patched paint / top-left head scribbled.
- Side face from `TestCase2.zip` (2902x2176, different part list and stencil ids): the two upper bolts are not fitted (holes visible), the two lower ones are. Found: stencil 30 and 31 absent, the rest present. Margin here is thinner: coverage of the missing bolts is 0.65 and 0.72 (the empty holes still produce circular edges), against 0.88 and above for fitted parts.
- Stress test on the front face (each of the 5 bolt sites erased in turn, plain and with brightness change plus shift): 10/10.
The roles of parts are derived from the mask (largest part = box, other big plates = surfaces), not from fixed ids; the ids in the two cases differ.

## Limits
- Thresholds were calibrated on these photos only (scribbled head: coverage 0.74, present parts at least 0.84, threshold 0.79). A new part type or camera needs recalibration.
- Expected answers (TestImage2 present, TestCase2 upper bolts absent) are my reading of the photos; ground truth was not provided.
- `stress_test.py` only covers the front-face case.
- One view cannot see hidden parts, depth, or tilt. See `docs/PROBLEM2_ARCHITECTURE.md` for position/size checking.
- No deep features were used (no model weights were reachable in the build environment). Swapping in a learned feature channel is a drop-in addition to `partcheck/evidence.py`.
