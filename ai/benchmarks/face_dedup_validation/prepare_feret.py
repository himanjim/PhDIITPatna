#!/usr/bin/env python3
"""
prepare_feret.py

Prepare the NIST Color FERET database so that the existing CelebA scripts in
this folder (calibrate_threshold_raccoon.py, celeba_1n_eval.py,
celeba_1n_fpir_recalibration.py, celeba_rethreshold_existing_results.py)
can be run on it without modification.

Those scripts expect:
    --images         a flat directory of decodable image files
    --identity-file  lines of "<filename> <identity>"
    --identity-split a JSON split with calibration_ids / evaluation_ids

Color FERET ships images as bzip2-compressed PPM files, which cv2.imread()
cannot open, so the frontal images (poses fa and fb) are decompressed
losslessly to PNG.

Outputs (under --out-root):
    images/<original stem>.png
    feret_identity_frontal.txt       all frontal images, labelled by subject
    feret_identity_crosssession.txt  multi-session subjects: one image from
                                     the earliest and one from the latest
                                     capture date; single-session subjects:
                                     one image (usable only as a non-mated
                                     probe, because the 1:N script requires
                                     two images for a gallery identity)
    feret_identity_split.json        identity-disjoint calibration/evaluation
                                     split in the format written by
                                     calibrate_threshold_raccoon.py
    feret_manifest.csv               per-image subject, date, pose, source

Split design: calibration identities are drawn only from subjects photographed
in a single session, so that every subject photographed on two or more dates
stays in the evaluation set for the cross-session 1:N test.

Excluded identities: 00700 is excluded by default because its frontal images
are near-identical in identity to subject 00647 (same sex and year of birth,
mean template cosine 0.74, far above any other cross-identity pair), i.e. an
apparent duplicate enrolment in the distributed labels.  Use --exclude-ids ""
to keep it.

The script is resumable: existing PNG files are not rewritten.  Use
--time-budget to stop after a given number of seconds.
"""

from __future__ import annotations

import argparse
import bz2
import csv
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

NAME_RE = re.compile(r"^(\d{5})_(\d{6})_([a-z]{2})(?:_([a-z]))?\.ppm\.bz2$")


def inventory(colorferet_root: Path, poses: set[str], excluded: set[str]):
    """List frontal Color FERET images from both DVDs."""
    rows = []
    for dvd in ("dvd1", "dvd2"):
        image_dir = colorferet_root / dvd / "data" / "images"
        if not image_dir.is_dir():
            raise SystemExit(f"Missing image directory: {image_dir}")
        for subject_dir in sorted(image_dir.iterdir()):
            if not subject_dir.is_dir():
                continue
            for path in sorted(subject_dir.iterdir()):
                m = NAME_RE.match(path.name)
                if not m or m.group(3) not in poses or m.group(1) in excluded:
                    continue
                rows.append(
                    {
                        "subject": m.group(1),
                        "date": m.group(2),
                        "pose": m.group(3),
                        "flag": m.group(4) or "",
                        "source": str(path),
                        "png": path.name[: -len(".ppm.bz2")] + ".png",
                    }
                )
    return rows


def decompress(rows, image_out: Path, budget_s: float):
    """Write lossless PNG copies; return (written, already_present, finished)."""
    image_out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    written = present = 0
    for row in rows:
        target = image_out / row["png"]
        if target.is_file() and target.stat().st_size > 0:
            present += 1
            continue
        raw = bz2.decompress(Path(row["source"]).read_bytes())
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not decode {row['source']}")
        tmp = target.with_suffix(".tmp.png")
        if not cv2.imwrite(str(tmp), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise RuntimeError(f"Could not write {tmp}")
        tmp.replace(target)
        written += 1
        if budget_s > 0 and time.time() - start > budget_s:
            return written, present, False
    return written, present, True


def preferred(images):
    """Prefer pose fa, then unflagged images, then filename order."""
    return sorted(images, key=lambda r: (r["pose"] != "fa", r["flag"] != "", r["png"]))[0]


def write_identity_files(rows, out_root: Path, seed: int, calibration_ids_n: int, excluded):
    by_subject = defaultdict(list)
    for row in rows:
        by_subject[row["subject"]].append(row)

    with (out_root / "feret_identity_frontal.txt").open("w", encoding="utf-8") as fh:
        for subject in sorted(by_subject):
            for row in sorted(by_subject[subject], key=lambda r: r["png"]):
                fh.write(f"{row['png']} {subject}\n")

    multi_session = []
    with (out_root / "feret_identity_crosssession.txt").open("w", encoding="utf-8") as fh:
        for subject in sorted(by_subject):
            by_date = defaultdict(list)
            for row in by_subject[subject]:
                by_date[row["date"]].append(row)
            dates = sorted(by_date)
            first = preferred(by_date[dates[0]])
            fh.write(f"{first['png']} {subject}\n")
            if len(dates) > 1:
                last = preferred(by_date[dates[-1]])
                fh.write(f"{last['png']} {subject}\n")
                multi_session.append(subject)

    # Same eligibility rule as calibrate_threshold_raccoon.make_identity_split:
    # at least two images per identity in the identity file used for calibration.
    eligible = sorted(s for s, imgs in by_subject.items() if len(imgs) >= 2)
    multi = set(multi_session)
    pool = [s for s in eligible if s not in multi]
    if calibration_ids_n >= len(pool):
        raise SystemExit("Too few single-session identities for the requested calibration size.")
    rng = random.Random(seed)
    rng.shuffle(pool)
    calibration = sorted(pool[:calibration_ids_n])
    calibration_set = set(calibration)
    evaluation = [s for s in eligible if s not in calibration_set]

    split = {
        "seed": seed,
        "eligible_identity_count": len(eligible),
        "calibration_identity_count": calibration_ids_n,
        "calibration_ids": calibration,
        "evaluation_ids": evaluation,
        "dataset": "NIST Color FERET, frontal poses fa/fb",
        "calibration_pool": "single-session subjects only",
        "multi_session_subjects_in_evaluation": len(multi & set(evaluation)),
        "excluded_ids": sorted(excluded),
    }
    (out_root / "feret_identity_split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    with (out_root / "feret_manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["png", "subject", "date", "pose", "flag", "source"])
        writer.writeheader()
        for row in sorted(rows, key=lambda r: r["png"]):
            writer.writerow({k: row[k] for k in writer.fieldnames})

    return {
        "subjects": len(by_subject),
        "frontal_images": len(rows),
        "eligible_identities": len(eligible),
        "multi_session_subjects": len(multi_session),
        "calibration_identities": len(calibration),
        "evaluation_identities": len(evaluation),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colorferet-root", type=Path, required=True, help="Folder containing dvd1 and dvd2.")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--poses", default="fa,fb")
    ap.add_argument("--exclude-ids", default="00700")
    ap.add_argument("--seed", type=int, default=20260919)
    ap.add_argument("--calibration-identities", type=int, default=400)
    ap.add_argument("--time-budget", type=float, default=0, help="Seconds; 0 means no limit.")
    ap.add_argument("--skip-images", action="store_true", help="Only (re)write the identity files.")
    args = ap.parse_args()

    excluded = {s.strip() for s in args.exclude_ids.split(",") if s.strip()}
    poses = {p.strip() for p in args.poses.split(",") if p.strip()}
    rows = inventory(args.colorferet_root, poses, excluded)
    args.out_root.mkdir(parents=True, exist_ok=True)
    print(f"[DATA] frontal images={len(rows):,} excluded_ids={sorted(excluded)}")

    if not args.skip_images:
        written, present, finished = decompress(rows, args.out_root / "images", args.time_budget)
        print(f"[PNG] written={written:,} already_present={present:,} finished={finished}")
        if not finished:
            print("[PNG] Time budget reached; rerun to continue.")
            return

    stats = write_identity_files(rows, args.out_root, args.seed, args.calibration_identities, excluded)
    print("[DONE]", json.dumps(stats))


if __name__ == "__main__":
    main()
