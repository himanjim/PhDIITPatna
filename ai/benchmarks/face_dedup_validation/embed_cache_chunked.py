#!/usr/bin/env python3
"""
embed_cache_chunked.py

Fill the embedding cache used by the face_dedup_validation scripts in
resumable chunks, using their own FaceEmbedder and embed_paths_with_cache from
face_embedding_backend.py.  This is only needed where a single process cannot
run long enough to embed the whole dataset (for example a CPU-only machine
with a per-command time limit).  The cache written here is the same NPZ format
the scripts read, so they then reuse it instead of re-running inference.

Paths are built exactly as the scripts build them: Path(--images) / filename.

--backend face_embedding_backend   cache for the CelebA-style scripts
--backend experiment_common        cache for pgu_beard_raccoon.py (its cache
                                   format carries model metadata); with
                                   --pgu-root the paths are taken from the
                                   PGU script's own scan_pgu(), conditions 1
                                   and 3 (add --pgu-sunglasses for 2 and 4).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts-dir", type=Path, required=True, help="face_dedup_validation folder")
    ap.add_argument("--images")
    ap.add_argument("--identity-file", type=Path)
    ap.add_argument("--backend", choices=["face_embedding_backend", "experiment_common"], default="face_embedding_backend")
    ap.add_argument("--pgu-root", type=Path)
    ap.add_argument("--pgu-sunglasses", action="store_true")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--time-budget", type=float, default=140)
    ap.add_argument("--model-pack", default="raccoon_l")
    args = ap.parse_args()

    sys.path.insert(0, str(args.scripts_dir))

    paths = []
    if args.pgu_root is not None:
        # Same selection as pgu_beard_raccoon.main(): subjects with conditions 1 and 3.
        from pgu_beard_raccoon import scan_pgu
        subjects, _, _ = scan_pgu(args.pgu_root)
        selected = set()
        for conditions in subjects.values():
            if 1 in conditions and 3 in conditions:
                selected.update((conditions[1], conditions[3]))
            if args.pgu_sunglasses and 2 in conditions and 4 in conditions:
                selected.update((conditions[2], conditions[4]))
        paths = [str(Path(p)) for p in sorted(selected)]
    else:
        if args.images is None or args.identity_file is None:
            raise SystemExit("--images and --identity-file are required without --pgu-root")
        image_root = Path(args.images)
        for line in args.identity_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and (image_root / parts[0]).is_file():
                paths.append(str(image_root / parts[0]))

    if args.backend == "experiment_common":
        from experiment_common import FaceEmbedder, embed_paths_with_cache, load_embedding_cache
        load_cache = lambda p: load_embedding_cache(Path(p), args.model_pack)
        make_embedder = lambda: FaceEmbedder(model_pack=args.model_pack, device="cpu", strict_one_face=False)
        cache_arg = Path(args.cache)
    else:
        from face_embedding_backend import FaceEmbedder, embed_paths_with_cache, load_embedding_cache
        load_cache = load_embedding_cache
        make_embedder = lambda: FaceEmbedder(
            backend="local",
            providers=["CPUExecutionProvider"],
            model_name=args.model_pack,
            strict_one_face=False,
        )
        cache_arg = args.cache

    start = time.time()
    done = set(load_cache(args.cache))
    todo = [p for p in paths if p not in done]
    print(f"[CACHE] total={len(paths)} cached={len(paths) - len(todo)} remaining={len(todo)}")
    if not todo:
        return

    embedder = make_embedder()
    all_failures = []
    while todo and time.time() - start < args.time_budget:
        batch, todo = todo[: args.chunk], todo[args.chunk:]
        _, failures = embed_paths_with_cache(batch, embedder, cache_arg, progress_every=args.chunk)
        all_failures.extend(failures)
    print(f"[CACHE] remaining={len(todo)} failures_this_run={len(all_failures)}")
    for f in all_failures:
        print("[FAIL]", f)


if __name__ == "__main__":
    main()
