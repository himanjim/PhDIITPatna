# DigiFace-1M distractor test (raccoon_l, 12 Dec 2026)

## What was run
- **Distractors:** DigiFace-1M part 2, first archive (`subjects_100000-133332_5_imgs.zip`), 33,333 synthetic identities.
  - Image 0 of each identity is a distractor: 33,231 embedded; 106 images (0.3%) had no detectable face.
  - Image 1 was also embedded for 1,000 identities as a synthetic same-person check.
- **Embedding:** DigiFace crops are not exactly in ArcFace alignment (landmarks off by about 6 px median), so each crop was upscaled ×2, padded to 320×320 and passed through the same `det_10g_wo` → `norm_crop` → `w600k_r50` path as real images (`digiface_embed.py`). Passing crops straight to the recogniser reproduces the pipeline embedding exactly (cosine 1.000000 on FERET).
- **Real data:** evaluation identities only, from the existing splits; the calibration identities that set the threshold are never used.
  - FERET: 590 identities, 1,828 images.
  - CASIA-FaceV5: 299 identities, 1,495 images.
- **Protocol** (`distractor_scale_eval.py`): 20 random enrolled/withheld halves of the real identities, with one enrolment image per identity. The first N synthetic faces (N = 0, 1,000, 3,000, 10,000 and 33,231) are added to the gallery. A hit means d² ≤ τ², as in `celeba_1n_eval.py`. The script was checked against an independent brute-force implementation.

## Results
### τ_L2 = 1.0766 (τ² = 1.159), the recommended threshold
- No real image fell within the threshold of any synthetic face, at any gallery size: 0/1,828 FERET and 0/1,495 CASIA at 33,231 distractors.
- The closest real-to-synthetic distance was 1.117 for FERET and 1.091 for CASIA.
- FNIR was 0% and rank-1 was 100% at every size; a synthetic face never ranked above the true mate.
- FPIR did not change as distractors were added:
  - FERET: 0.000%.
  - CASIA: 0.193%. This comes entirely from real CASIA lookalike pairs; 416/468 and 113/460 were inspected and are different people.

### τ_L2 = 1.15 (legacy)
- Synthetic false alarms grew with gallery size, to 0.55% of FERET searches and 2.61% of CASIA searches at 33,231 distractors.
- CASIA FPIR rose from 9.2% to 11.4%.

## How far the synthetic result can be trusted
- **Synthetic faces sit closer to each other than to real faces.**
  - Within DigiFace, 25% of the first 2,000 synthetic identities have another synthetic identity within 1.0766.
  - Synthetic same-person pairs have a median L2 of 0.915, and only 91% fall within 1.0766.
- **Synthetic distractors match real faces far less often than real strangers do.** The per-comparison match rate at τ = 1.15 is:

  | Dataset | Synthetic | Real strangers | Difference |
  |---|---|---|---|
  | FERET | 1.8e-7 | 3.0e-6 | about 17× |
  | CASIA | 9.5e-7 | 6.9e-4 | about 730× |

  The synthetic test therefore **understates** how fast false alarms grow with gallery size. It is a lower bound, not an estimate for real voters.

## Extrapolating with real per-comparison rates at τ = 1.0766
FPIR(N) ≈ 1 − exp(−pN), where p is the per-comparison match rate. This is a first-order approximation, because lookalikes cluster in real populations.

| Source of p | p | N = 10,000 | N = 100,000 | N = 1,000,000 |
|---|---|---|---|---|
| FERET real (0 of 1,666,871 pairs; 95% upper bound) | ≤ 1.8e-6 | ≤ 1.8% | ≤ 16.5% | ≤ 83% |
| CASIA real (25 of 1,113,775 pairs) | 2.2e-5 | 20% | 89% | ~100% |
| DigiFace synthetic (0 hits; 95% upper bound) | ≤ 2.7e-8 | ≈ 0% | ≤ 0.3% | ≤ 2.7% |

The threshold was calibrated for galleries of a few hundred. At constituency scale, real-person false alarms with this open-source model are expected to grow roughly in proportion to gallery size, as NIST FRTE also reports for large galleries.

## Combined real gallery: FERET + CASIA + PGU-Face (`../digiface_combined_raccoon_l/`)
- **Data:** 1,102 real identities and 3,738 images. FERET and CASIA contribute their evaluation identities; PGU-Face contributes all subjects except 206, whose two files are byte-identical to subject 125's. Enrolment uses PGU's clean image and the bearded image is the mated search.
- **Protocol:** same as above, with roughly 550 enrolled identities per repeat, 20 repeats, and the gallery run with and without the 33,231 synthetic faces.

| τ_L2 | FPIR (real only) | FPIR (+33,231 synthetic) | FNIR | Rank-1 |
|---|---|---|---|---|
| 1.0766 | 0.158% | 0.158% | 0.034% | 99.94% |
| 1.134 | 2.34% | 2.85% | 0.034% | 99.94% |
| 1.15 | 4.39% | 5.52% | 0.034% | 99.94% |

- **The single miss** is PGU subject 86 (L2 1.209), the only genuine pair above 1.0766 across 6,199 genuine pairs.
- **Cross-dataset pairs:** none of the 4.1 million pairs falls within 1.0766. The smallest distances are 1.129 (FERET–CASIA), 1.150 (FERET–PGU) and 1.213 (CASIA–PGU). Faces photographed in different studios are easy to tell apart, so the real false alarms come from within a dataset.
- **Within-dataset pairs at 1.0766:**
  - FERET: 0.
  - CASIA: 25 image pairs (2.2e-5), all different people.
  - PGU: 8 image pairs, coming from subjects 21/29 and 185/24. Each of these pairs matches on all four image combinations, at distances typical of the same person (0.55–0.75; the PGU same-person median is 0.579). The photographs alone cannot tell whether they show the same man recorded twice or close relatives; this remains unverified.
- **Excluding PGU 29 and 24** (sensitivity run, `../digiface_combined_raccoon_l/combined_excl_pgu_pairs_*`) brings FPIR at 1.0766 to 0.064%, with FNIR at 0.038%.

## Files
- `*_split_results.csv`: FPIR (real and synthetic hits), FNIR and rank-1 per gallery size and threshold.
- `*_per_search_synthetic.csv`: the share of real images whose nearest synthetic face lies within the threshold, and the per-distractor rate.
- `*_nearest_synthetic.csv`: the nearest synthetic identity and distance for every real image.
- `*_summary.json` and `*_log.txt`.

DigiFace-1M is released for non-commercial research. Its images and these embeddings are not redistributed.
