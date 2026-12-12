# Face De-duplication Validation

This folder contains the reproducible evaluation code and compact result artefacts used to validate the face de-duplication component of the PhD prototype on AI- and blockchain-enabled internet voting.

The experiments address four questions:

1. Which face-match threshold should the current InsightFace implementation use, calibrated for pairwise matching and for 1:N search?
2. Does exact 1:N FAISS search find a returning voter in an election-day gallery, and how often does it wrongly flag someone who has not voted?
3. Does that hold when the same person returns months or years later?
4. Does ordinary beard/stubble appearance change reduce the probability of finding the same person in the gallery?

The code in this folder is evaluation-oriented. It is separate from the operational Triton/FAISS services elsewhere in the repository.

## Experimental stack

The validation experiments use:

- InsightFace Python Library 2.x
- `raccoon_l` model pack (SCRFD `det_10g_wo` detector, `w600k_r50` recogniser)
- 512-dimensional L2-normalised face embeddings
- ONNX Runtime (GPU or CPU)
- FAISS `IndexFlatL2` for exact nearest-neighbour search

FAISS `IndexFlatL2` returns squared Euclidean distance. Where an experiment reports a true L2 threshold `tau_l2`, the corresponding FAISS threshold is `tau_l2 ** 2`.

The pinned environment in `requirements.txt` (Python 3.14, InsightFace 2.0, GPU) is the Windows set-up. The CASIA-FaceV5, Color FERET and PGU-Face results committed here were produced on CPU with Python 3.10, InsightFace 2.1, ONNX Runtime 1.23.2 and FAISS 1.16.1 (`results/runtime_environment_cpu_runs.json`). The `raccoon_l` model files are identical in both set-ups (SHA-256 verified by `download_raccoon_l.py`), and the CPU run reproduced the earlier GPU PGU-Face run exactly: the same 20 detection failures and the same results at `tau_l2 = 1.15`.

The earlier deployment and throughput experiments in the wider repository use the previously established `buffalo_l`/Triton/TensorRT pipeline. The experiments here are complementary validation runs and do not replace those benchmarks.

## Datasets

The datasets are not redistributed in this repository. Each must be obtained from its official distributor under its own licence.

### CASIA-FaceV5

500 subjects, five 640×480 colour images each, captured seated in front of a webcam. All five images of a subject were taken within about four minutes, so CASIA-FaceV5 tests webcam-quality capture, not the passage of time. Subject 314 is excluded because it is the same person as subject 020, enrolled under two IDs on two capture dates. That leaves 499 subjects and 2,495 images, with a 200/299 calibration/evaluation identity split (`casia_identity_split.json`).

### Color FERET (NIST)

994 subjects photographed in a studio between 1993 and 1996. Only the frontal poses `fa` and `fb` are used: 2,720 images after excluding subject 00700, which is the same person as subject 00647 enrolled under two IDs. 173 subjects were photographed on two or more dates, 79 of them more than a year apart. Calibration identities are drawn only from single-session subjects, so all 173 multi-session subjects remain in the evaluation set. The split is 400/592 identities (`feret_identity_split.json`).

### PGU-Face

224 subjects, each photographed in four conditions. The primary test compares condition 1 (clean or nearly clean-shaven) with condition 3 (beard/stubble), in both directions. Two data issues affect the results:

- subjects 125 and 206 contain byte-identical image files, i.e. one person stored in two folders;
- subjects 21 and 29 are very close look-alikes;
- subjects 185 and 24 match as closely as 21 and 29. In both pairs, every image combination lies at a distance typical of the same person, and the images alone cannot show whether each pair is one person recorded twice or close relatives.

### DigiFace-1M (synthetic distractors)

Synthetic faces rendered with a computer-graphics pipeline (Bae et al., WACV 2023), released for non-commercial research. They depict no real persons. Only the first archive of part 2 is used (`subjects_100000-133332_5_imgs.zip`: 33,333 identities, five 112×112 images each). Image 0 of each identity serves as a distractor. The crops are close to, but not exactly in, ArcFace alignment (median landmark deviation about 6 px), so `digiface_embed.py` re-detects and re-aligns them through the same pipeline as the real images.

## Repository layout

```text
face_dedup_validation/
├── README.md
├── .gitignore
├── requirements.txt
├── setup_windows_py314.ps1
├── check_environment.py
├── download_raccoon_l.py
├── experiment_common.py
├── face_embedding_backend.py
├── prepare_casia.py
├── prepare_feret.py
├── embed_cache_chunked.py
├── calibrate_threshold_raccoon.py
├── celeba_1n_eval.py
├── celeba_1n_fpir_recalibration.py
├── celeba_rethreshold_existing_results.py
├── pgu_beard_raccoon.py
├── digiface_embed.py
├── build_combined_gallery.py
├── distractor_scale_eval.py
├── casia_identity_split.json
├── feret_identity_split.json
└── results/
```

The datasets, model cache, Python virtual environment, embedding caches and large per-query result files are excluded from Git.

## Scripts

### Data preparation

- `prepare_casia.py` writes a `<filename> <identity>` identity file for CASIA-FaceV5. Filenames are relative to the dataset root, for example `000/000_0.bmp 000`. Subject 314 is excluded by default.
- `prepare_feret.py` decompresses the Color FERET frontal images (`fa`, `fb`; distributed as bzip2-compressed PPM) losslessly to PNG. It then writes `feret_identity_frontal.txt`, `feret_identity_crosssession.txt`, `feret_identity_split.json` and `feret_manifest.csv`. In the cross-session file, each multi-session subject has one image from its earliest and one from its latest capture date. Single-session subjects have one image, so they act only as non-mated probes. Subject 00700 is excluded by default. The script is resumable.
- `embed_cache_chunked.py` fills the embedding cache in resumable chunks. It uses the scripts' own embedder and cache functions: `face_embedding_backend` for the 1:N scripts, and `experiment_common` with `--pgu-root` for the PGU-Face script. It is only needed where one process cannot run long enough to embed a whole dataset, for example a CPU-only machine with a time limit. On a GPU workstation the scripts below fill their caches themselves.

### Evaluation

The 1:N scripts take any dataset given as an image root (`--images`), an identity file (`--identity-file`, lines of `<filename> <identity>`) and an identity split. Their `celeba_` filenames and output names are historical; nothing in them is specific to one dataset.

- `calibrate_threshold_raccoon.py` calibrates a pairwise threshold at a target false-match rate (FMR), here 0.1%, on calibration identities only.
- `celeba_1n_eval.py` runs exact FAISS 1:N search on held-out identities at several gallery sizes. For each gallery identity it enrols one image and searches with another (a mated probe). Images of identities absent from the gallery are non-mated probes.
- `celeba_1n_fpir_recalibration.py` selects thresholds from the search-level false-positive identification rate (FPIR). It runs 25 repeated 1:N searches over the calibration identities, then re-thresholds an existing 1:N run without re-embedding.
- `celeba_rethreshold_existing_results.py` applies candidate thresholds to saved 1:N query details.
- `pgu_beard_raccoon.py` evaluates clean-shaven versus beard/stubble change on PGU-Face. A duplicate counts as detected only when the true subject is the nearest gallery identity and lies within the threshold. The script audits the dataset structure before inference.

### Gallery-size stress test

- `digiface_embed.py` embeds DigiFace-1M crops resumably into shards: crop ×2, pad to 320×320, then `det_10g_wo` → `norm_crop` → `w600k_r50`. It runs on CPU; `--time-budget` limits each call.
- `build_combined_gallery.py` pools the Color FERET and CASIA-FaceV5 evaluation identities with PGU-Face (all subjects except 206) into one embedding cache, identity file and split, with dataset-prefixed identities.
- `distractor_scale_eval.py` searches a real gallery with 0 to N synthetic identities added. It runs 20 random enrolled/withheld partitions of the evaluation identities and searches every image of a withheld identity. It reports FPIR (split into real and synthetic hits), FNIR, Rank-1 and the per-distractor match rate. A hit means `d² <= tau²`, as in `celeba_1n_eval.py`.

## Key results

### Thresholds

| Calibration | Dataset | `tau_l2` | FAISS `tau_sq` | Calibration result |
|---|---|---:|---:|---|
| Pairwise, FMR 0.1% | CASIA-FaceV5 | 1.134 | 1.2860 | FMR 0.098%, FNMR 0% |
| Pairwise, FMR 0.1% | Color FERET | 1.246 | 1.5525 | FMR 0.098%, FNMR 0% |
| **Search-level, FPIR 0.3%** | **CASIA-FaceV5** | **1.077** | **1.1590** | FPIR 0.80%, FNIR 0% (1,250 non-mated searches) |
| Search-level, FPIR 0.3% | Color FERET | 1.117 | 1.2478 | FPIR 0.40%, FNIR 0% (2,475 non-mated searches) |

**Recommended operating threshold: `tau_l2 = 1.077` (FAISS `tau_sq = 1.159`).** It is the strictest of the four, and it gave no false positive identifications and no missed duplicates on CASIA-FaceV5 and Color FERET, including the cross-session test. It also leaves PGU-Face results unchanged.

In both search-level calibrations, the FPIR observed on the calibration set is above the 0.3% target. The reason is that the threshold falls on a single near-look-alike pair that recurs across the 25 repeated trials: FERET 00054/00168, and a single recurring CASIA non-mated probe at `L2 = 1.0766`. The 0.3% and 0.1% targets therefore select the same threshold.

### CASIA-FaceV5 1:N identification (299 evaluation identities)

| Gallery | Mated | Non-mated | Rank-1 | FNIR @1.077 | FPIR @1.077 | FPIR @1.134 (pairwise) | FPIR @1.150 (legacy) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 50 | 645 | 100% | 0% | 0% | 1.40% | 2.95% |
| 100 | 100 | 545 | 100% | 0% | 0% | 3.67% | 7.16% |
| 150 | 150 | 445 | 100% | 0% | 0% | 4.49% | 9.89% |
| 200 | 200 | 345 | 100% | 0% | 0% | 5.80% | 12.17% |
| 250 | 250 | 245 | 100% | 0% | 0% | 5.31% | 12.65% |

### Color FERET 1:N identification (592 evaluation identities)

This test uses the same protocol as before: one randomly chosen enrolment image and one other image of the same subject, so most mated pairs are same-session `fa`/`fb` pairs.

| Gallery | Mated | Non-mated | Rank-1 | FNIR @1.117 | FPIR @1.117 | FPIR @1.150 | FPIR @1.246 (pairwise) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 99 | 98 | 1,072 | 100% | 0% | 0% | 0% | 10.45% |
| 199 | 198 | 872 | 100% | 0% | 0% | 0% | 18.58% |
| 296 | 295 | 678 | 100% | 0% | 0% | 0% | 22.57% |
| 395 | 393 | 481 | 100% | 0% | 0% | 0% | 26.40% |
| 495 | 492 | 282 | 100% | 0% | 0% | 0% | 35.46% |

### Color FERET cross-session 1:N (returning voter)

In this test the enrolment image and the probe always come from different capture dates. The 165 mated pairs have a median gap of 272 days (range 4–1,031); 73 are more than a year apart.

| Gallery | Mated | Non-mated | Rank-1 | FNIR @1.117 | FPIR @1.117 | FPIR @1.150 | FPIR @1.246 (pairwise) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 48 | 661 | 100% | 0% | 0% | 0% | 3.78% |
| 98 | 97 | 562 | 100% | 0% | 0% | 0% | 8.54% |
| 148 | 146 | 463 | 100% | 0% | 0% | 0% | 10.58% |
| 168 | 165 | 424 | 100% | 0% | 0% | 0% | 11.08% |

The largest mated cross-session distance was `L2 = 0.887`. The smallest non-mated nearest-neighbour distance was `L2 = 1.155`. Both lie on the correct side of `tau_l2 = 1.077`.

### PGU-Face beard/stubble robustness

The dataset audit recognised 224 subjects and 896 mapped images, with no unexpected files and no duplicate mappings. 20 of the 448 clean/beard images produced no face (9 clean, 11 beard), leaving 209 subjects with usable embeddings in both conditions.

| Direction | Queries | Rank-1 | Duplicate detection | FNIR (95% CI) |
|---|---:|---:|---:|---:|
| Clean → beard | 209 | 99.04% | 98.56% | 1.44% (0.49–4.13%) |
| Beard → clean | 209 | 99.04% | 98.56% | 1.44% (0.49–4.13%) |

These results are identical at `tau_l2 = 1.077`, `1.134` and `1.150`. The single thresholded miss, subject 86, is correctly ranked first at `L2 = 1.209`. Every other genuine pair lies at or below `L2 = 0.873`.

Both wrong Rank-1 results fall well inside the threshold, so they still raise a de-duplication alert, only against the wrong record. One is subjects 125/206, which contain byte-identical files. The other is the look-alike pair 21/29.

### Failure to acquire

Faces were not detected in:

- 0 of 2,495 CASIA-FaceV5 images;
- 23 of 2,720 Color FERET frontal images (0.85%), mostly extreme close-ups in which the face fills the frame;
- 20 of 448 PGU-Face clean/beard images.

These cases are reported separately in each run's `embedding_failures.csv`. Operationally, failure to acquire triggers re-capture.

### Synthetic distractors and combined real gallery

20 random partitions; gallery = enrolled real identities + N synthetic identities.

| Gallery | Synthetic N | Mated / non-mated searches | Rank-1 within 1.077 | FNIR at 1.077 | FPIR at 1.077 | FPIR at 1.15 |
|---|---:|---:|---:|---:|---:|---:|
| Color FERET | 0 | 12,198 / 18,482 | 100.00% | 0.00% | 0.00% | 0.10% |
| Color FERET | 33,231 | 12,198 / 18,482 | 100.00% | 0.00% | 0.00% | 0.69% |
| CASIA-FaceV5 | 0 | 11,920 / 15,000 | 100.00% | 0.00% | 0.19% | 9.21% |
| CASIA-FaceV5 | 33,231 | 11,920 / 15,000 | 100.00% | 0.00% | 0.19% | 11.43% |
| FERET + CASIA + PGU (1,102 ids) | 0 | 26,567 / 37,313 | 99.94% | 0.03% | 0.16% | 4.39% |
| FERET + CASIA + PGU (1,102 ids) | 33,231 | 26,567 / 37,313 | 99.94% | 0.03% | 0.16% | 5.52% |

- **At 1.077, synthetic faces added no hits.** No real image fell within the threshold of a synthetic identity; the closest were L2 1.117 (FERET) and 1.091 (CASIA). FPIR at 1.077 comes only from real look-alikes within CASIA-FaceV5 and PGU-Face. Treating PGU 21/29 and 185/24 as duplicates gives a combined FPIR of 0.06%.
- **Pooling datasets added no hits.** None of the 4.1 million cross-dataset non-mated pairs lies within 1.077.
- **Synthetic distractors understate the risk.** At 1.15 a synthetic identity is about 17× (FERET) to 730× (CASIA) less likely than a real stranger to match, so this test is a lower bound. Real per-comparison rates at 1.077 extrapolate to FPIR ≤ 1.8% at N = 10,000 (FERET, upper bound) and about 20% (CASIA). See `results/digiface_distractor_raccoon_l/README.md`.

### Interpretation of scale

The galleries here contain at most about 500 identities. Zero false positive identifications in 245–1,072 non-mated searches bounds FPIR at roughly 0.4–1.5% (95% upper limit), not at zero. The pairwise-calibrated rows show why a threshold has to be calibrated for search: at a fixed threshold, FPIR rises with gallery size. Larger electoral galleries will need the threshold re-checked with search-level calibration at the relevant scale.

The voting architecture therefore treats a biometric hit as a de-duplication alert to be reconciled with the voter-held credential, electoral-roll record and election-scoped voter reference, rather than as an autonomous ground for rejecting a voter.

## Environment setup

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r .\requirements.txt
python .\download_raccoon_l.py
python .\check_environment.py
```

If using the provided setup helper:

```powershell
.\setup_windows_py314.ps1
```

Add `--cpu` to the commands below on a machine without CUDA.

## Reproducing the results

Data layout used in the commands:

```text
data/
├── CASIA-FaceV5/          000/ ... 499/   (one copy of the extracted dataset)
├── colorferet/            dvd1/  dvd2/    (extracted Color FERET DVDs)
├── colorferet_frontal/    created by prepare_feret.py
└── pgu/                   1/ ... 224/
```

### CASIA-FaceV5

```powershell
python .\prepare_casia.py --root .\data\CASIA-FaceV5 --out .\data\casia_identity.txt
python .\calibrate_threshold_raccoon.py --images .\data\CASIA-FaceV5 --identity-file .\data\casia_identity.txt --identity-split .\casia_identity_split.json --calibration-identities 200 --seed 20260919 --cache .\cache\casia_raccoon_l.npz --out-dir .\results\calibration_raccoon_l_casia
python .\celeba_1n_eval.py --images .\data\CASIA-FaceV5 --identity-file .\data\casia_identity.txt --identity-split .\casia_identity_split.json --calibration-json .\results\calibration_raccoon_l_casia\calibration_summary.json --gallery-sizes 50,100,150,200,250 --cache .\cache\casia_raccoon_l.npz --out-dir .\results\casia_1n_raccoon_l
python .\celeba_1n_fpir_recalibration.py --images .\data\CASIA-FaceV5 --identity-file .\data\casia_identity.txt --split-file .\casia_identity_split.json --embedding-cache .\cache\casia_raccoon_l.npz --gallery-size 150 --repeats 25 --nonmated-per-repeat 200 --existing-query-details .\results\casia_1n_raccoon_l\celeba_1n_query_details.csv --out-dir .\results\calibration_1n_fpir_raccoon_l_casia
```

### Color FERET

```powershell
python .\prepare_feret.py --colorferet-root .\data\colorferet --out-root .\data\colorferet_frontal
python .\calibrate_threshold_raccoon.py --images .\data\colorferet_frontal\images --identity-file .\data\colorferet_frontal\feret_identity_frontal.txt --identity-split .\feret_identity_split.json --calibration-identities 400 --seed 20260919 --cache .\cache\feret_raccoon_l.npz --out-dir .\results\calibration_raccoon_l_feret
python .\celeba_1n_eval.py --images .\data\colorferet_frontal\images --identity-file .\data\colorferet_frontal\feret_identity_frontal.txt --identity-split .\feret_identity_split.json --calibration-json .\results\calibration_raccoon_l_feret\calibration_summary.json --gallery-sizes 100,200,300,400,500 --cache .\cache\feret_raccoon_l.npz --out-dir .\results\feret_1n_raccoon_l
python .\celeba_1n_fpir_recalibration.py --images .\data\colorferet_frontal\images --identity-file .\data\colorferet_frontal\feret_identity_frontal.txt --split-file .\feret_identity_split.json --embedding-cache .\cache\feret_raccoon_l.npz --gallery-size 300 --repeats 25 --nonmated-per-repeat 200 --existing-query-details .\results\feret_1n_raccoon_l\celeba_1n_query_details.csv --out-dir .\results\calibration_1n_fpir_raccoon_l_feret
python .\celeba_1n_eval.py --images .\data\colorferet_frontal\images --identity-file .\data\colorferet_frontal\feret_identity_crosssession.txt --identity-split .\feret_identity_split.json --calibration-json .\results\calibration_raccoon_l_feret\calibration_summary.json --gallery-sizes 50,100,150,170 --cache .\cache\feret_raccoon_l.npz --out-dir .\results\feret_1n_crosssession_raccoon_l
python .\celeba_rethreshold_existing_results.py --thresholds .\results\calibration_1n_fpir_raccoon_l_feret\fpir_threshold_candidates.csv --query-details .\results\feret_1n_crosssession_raccoon_l\celeba_1n_query_details.csv --out-dir .\results\feret_1n_crosssession_rethresholded
```

`prepare_feret.py` writes `feret_identity_split.json` into its output folder. With the same seed and calibration size it reproduces the committed file.

### DigiFace-1M distractors and combined gallery

The FERET, CASIA and PGU caches are those written by the commands above.

```powershell
python .\digiface_embed.py --zip .\data\DigiFace1M\subjects_100000-133332_5_imgs.zip --out .\cache\digiface_shards --shard 125 --time-budget 100000
python .\distractor_scale_eval.py --name feret --cache .\cache\feret_raccoon_l.npz --identity-file .\data\colorferet_frontal\feret_identity_frontal.txt --image-root .\data\colorferet_frontal\images --split .\feret_identity_split.json --shards .\cache\digiface_shards --out .\results\digiface_distractor_raccoon_l
python .\distractor_scale_eval.py --name casia --cache .\cache\casia_raccoon_l.npz --identity-file .\data\casia_identity.txt --image-root .\data\CASIA-FaceV5 --split .\casia_identity_split.json --shards .\cache\digiface_shards --out .\results\digiface_distractor_raccoon_l
python .\build_combined_gallery.py --feret-cache .\cache\feret_raccoon_l.npz --feret-identity-file .\data\colorferet_frontal\feret_identity_frontal.txt --feret-image-root .\data\colorferet_frontal\images --feret-split .\feret_identity_split.json --casia-cache .\cache\casia_raccoon_l.npz --casia-identity-file .\data\casia_identity.txt --casia-image-root .\data\CASIA-FaceV5 --casia-split .\casia_identity_split.json --pgu-cache .\cache\pgu_raccoon_l.npz --pgu-image-root .\data\pgu --out-dir .\cache\combined
python .\distractor_scale_eval.py --name combined --cache .\cache\combined\combined_cache.npz --identity-file .\cache\combined\combined_identity.txt --image-root /combined --split .\cache\combined\combined_split.json --shards .\cache\digiface_shards --sizes 0 33231 --tau-l2 1.0766 1.134 1.15 --out .\results\digiface_combined_raccoon_l
python .\distractor_scale_eval.py --name combined_excl_pgu_pairs --cache .\cache\combined\combined_cache.npz --identity-file .\cache\combined\combined_identity.txt --image-root /combined --split .\results\digiface_combined_raccoon_l\combined_split_sens.json --shards .\cache\digiface_shards --sizes 0 33231 --tau-l2 1.0766 1.134 1.15 --out .\results\digiface_combined_raccoon_l
```

### PGU-Face at the CASIA thresholds

`pgu_beard_raccoon.py` reads the threshold from `selected.tau_l2` of a calibration JSON. `results/calibration_1n_fpir_raccoon_l_casia/casia_fpir_threshold_for_pgu.json` carries the CASIA search-level threshold in that format.

```powershell
python .\pgu_beard_raccoon.py --root .\data\pgu --calibration-json .\results\calibration_1n_fpir_raccoon_l_casia\casia_fpir_threshold_for_pgu.json --model-pack raccoon_l --cache .\cache\pgu_raccoon_l.npz --also-test-legacy-1-15 --out-dir .\results\pgu_beard_casia_fpir
python .\pgu_beard_raccoon.py --root .\data\pgu --calibration-json .\results\calibration_raccoon_l_casia\calibration_summary.json --model-pack raccoon_l --cache .\cache\pgu_raccoon_l.npz --also-test-legacy-1-15 --out-dir .\results\pgu_beard_casia_pairwise
```

## Result artefacts retained in Git

| Directory | Contents |
|---|---|
| `calibration_raccoon_l_casia/`, `calibration_raccoon_l_feret/` | pairwise calibration summary, threshold sweep, embedding failures |
| `calibration_1n_fpir_raccoon_l_casia/`, `calibration_1n_fpir_raccoon_l_feret/` | search-level threshold candidates and summary, repeat-level statistics, re-thresholded 1:N summary |
| `casia_1n_raccoon_l/`, `feret_1n_raccoon_l/`, `feret_1n_crosssession_raccoon_l/` | 1:N summary, run configuration, embedding failures |
| `feret_1n_crosssession_rethresholded/` | cross-session summary at each candidate threshold |
| `pgu_beard_casia_fpir/`, `pgu_beard_casia_pairwise/` | PGU-Face summary, query details, audit files, run configuration |
| `digiface_distractor_raccoon_l/` | FERET and CASIA results with 0–33,231 synthetic identities: partition results, per-search synthetic hits, nearest synthetic identity per real image, summaries, README with interpretation |
| `digiface_combined_raccoon_l/` | combined real gallery results (with and without PGU 29 and 24), its identity file and splits |
| `runtime_environment_cpu_runs.json` | software versions of the CPU runs |

`run_config.json` files record the absolute paths of the machine that produced them.

## Files intentionally excluded

```text
.venv/
cache/
data/
__pycache__/
*.pyc
*.zip
```

DigiFace-1M images and their embedding shards (`cache/digiface_shards/`) are not committed either.

Embedding caches are excluded because they are derived biometric templates and can be regenerated from the source datasets. Third-party face datasets are also excluded and must be obtained under their original licences.

Large per-query output files are excluded from routine Git history. Wherever they occur under `results/`, these are:

```text
celeba_1n_query_details.csv
celeba_1n_query_details_rethresholded.csv
mated_search_results_calibration.csv
nonmated_nearest_distance_l2.csv
```

## Reproducibility notes

`casia_identity_split.json` and `feret_identity_split.json` fix the calibration/evaluation identity splits used in the reported experiments. Result directories include runtime and configuration JSON files; keep these with the aggregate CSVs so that model, threshold and environment settings can be traced. Do not mix embedding caches generated by different InsightFace model packs.

An earlier version of this study used CelebA as a large-gallery stress test. CelebA was replaced by CASIA-FaceV5 and Color FERET for three reasons:

- it consists of unconstrained web images of public figures, which likely overlap the identities used to train the recognition model;
- it contains identity-label noise;
- it does not resemble booth capture.

The earlier CelebA artefacts remain available in the Git history.

## Interpretation

The face-search component is not intended to make an autonomous voter-eligibility decision. In the proposed voting workflow:

```text
voter credential / electoral-roll validation
        +
liveness
        +
1:N biometric de-duplication
        +
prior election-day voting record
        ↓
normal processing or supervised adjudication
```

A biometric candidate match is therefore an anomaly/de-duplication signal. Documentary and election-scoped identity evidence remain part of the decision process.

## Research context

These experiments support the AI component of the PhD research on secure, scalable and verifiable internet voting for India. They provide reproducible evidence of face de-duplication behaviour under webcam capture (CASIA-FaceV5), time between captures (Color FERET) and facial-hair change (PGU-Face). They also include a gallery-size stress test with synthetic distractors (DigiFace-1M). They do not claim demographic representativeness for the Indian electorate. CASIA-FaceV5 is East Asian, and Color FERET is predominantly White with few South Asian subjects.
