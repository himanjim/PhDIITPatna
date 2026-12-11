#!/usr/bin/env python3
"""
prepare_casia.py

Write a CelebA-style identity file for CASIA-FaceV5 so that
calibrate_threshold_raccoon.py, celeba_1n_eval.py and
celeba_1n_fpir_recalibration.py can run on it unchanged.

CASIA-FaceV5 layout:  <root>/<subject>/<subject>_<k>.bmp   (500 subjects x 5)

Output line format:   <subject>/<subject>_<k>.bmp <subject>
so that the scripts' Path(--images) / filename resolves to the image.

Subject 314 is excluded by default: its images match subject 020 far more
closely than any other cross-identity pair (mean template cosine 0.88, every
cross-pair image score 0.56-0.82), i.e. the same person enrolled under two IDs
on two capture dates.  Use --exclude-ids "" to keep it.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="Folder containing 000 ... 499")
    ap.add_argument("--out", type=Path, required=True, help="Identity file to write")
    ap.add_argument("--exclude-ids", default="314")
    args = ap.parse_args()

    excluded = {s.strip() for s in args.exclude_ids.split(",") if s.strip()}
    lines = []
    subjects = 0
    for subject_dir in sorted(p for p in args.root.iterdir() if p.is_dir()):
        if subject_dir.name in excluded:
            continue
        images = sorted(p.name for p in subject_dir.iterdir() if p.suffix.lower() == ".bmp")
        if images:
            subjects += 1
            lines.extend(f"{subject_dir.name}/{name} {subject_dir.name}" for name in images)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] subjects={subjects} images={len(lines)} excluded={sorted(excluded)} -> {args.out}")


if __name__ == "__main__":
    main()
