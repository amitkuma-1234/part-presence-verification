#!/usr/bin/env python3
"""Part presence verification: CAD stencil mask + real photo -> which parts are present / absent.

Usage
  python verify_parts.py --real photo.png --cad cad.png --mask Mask.bmp --json parts.json --out results/ [--reference golden.png]
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from partcheck.pipeline import verify_case


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, nargs="+", help="one or more real photos")
    ap.add_argument("--cad", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--reference", help="optional photo of a known-good part (adds a change-detection column)")
    a = ap.parse_args()
    for p in a.real:
        tag = os.path.splitext(os.path.basename(p))[0]
        verify_case(p, a.mask, a.json, a.cad, a.out, tag, reference_path=a.reference)


if __name__ == "__main__":
    main()
