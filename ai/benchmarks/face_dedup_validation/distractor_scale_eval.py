"""Open-set 1:N search with synthetic DigiFace-1M distractors added to a real gallery.

The real part follows the repository protocol: evaluation identities only (the
calibration identities that fixed the threshold are never used), one enrolment
image per gallery identity, the remaining images of that identity as mated
searches, and identities withheld from the gallery as non-mated searches. A hit
is declared when the squared L2 distance is <= tau^2, as in celeba_1n_eval.py.

To this gallery the first N synthetic identities (fixed random order) are added.
Two quantities are reported for every N and threshold:

* the per-search synthetic false-alarm rate: the share of ALL real evaluation
  images whose nearest synthetic distractor lies within the threshold, and the
  per-distractor match probability p derived from it;
* repeated enrolled/withheld splits of the real identities, giving FPIR
  (split into hits on real and on synthetic entries), FNIR, rank-1
  identification and the rate at which a synthetic face is the top hit within tau.

Synthetic self-checks (same-identity and different-identity distances among the
DigiFace images) are reported separately as context.
"""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load_real(cache, identity_file, image_root, eval_ids):
    d = np.load(cache, allow_pickle=True)
    root = os.path.normpath(image_root) + os.sep
    by_rel = {}
    for p, e in zip(d['paths'], d['embeddings']):
        p = os.path.normpath(str(p))
        if p.startswith(root):
            by_rel[p[len(root):].replace(os.sep, '/')] = e
    eval_ids = set(eval_ids)
    imgs = {}
    with open(identity_file) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 2 or parts[1] not in eval_ids:
                continue
            if parts[0] in by_rel:
                imgs.setdefault(parts[1], []).append(parts[0])
    ids = sorted(imgs)
    paths, labels, emb = [], [], []
    for i in ids:
        for r in sorted(imgs[i]):
            paths.append(r)
            labels.append(i)
            emb.append(by_rel[r])
    return paths, np.array(labels), np.asarray(emb, np.float64)


def load_synthetic(shard_dir):
    paths, status, emb = [], [], []
    for f in sorted(glob.glob(os.path.join(shard_dir, 'shard_*.npz'))):
        if f.endswith('.tmp.npz'):
            continue
        d = np.load(f, allow_pickle=True)
        paths += [str(x) for x in d['paths']]
        status += [str(x) for x in d['status']]
        emb.append(d['embeddings'])
    emb = np.concatenate(emb).astype(np.float64)
    ok = np.array([s == 'ok' for s in status])
    return paths, ok, emb


def sq_dist(a, b):
    return np.maximum(0.0, 2.0 - 2.0 * (a @ b.T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--identity-file', required=True)
    ap.add_argument('--image-root', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--shards', required=True)
    ap.add_argument('--sizes', type=int, nargs='+', default=[0, 1000, 3000, 10000, 33333])
    ap.add_argument('--tau-l2', type=float, nargs='+', default=[1.0766, 1.15])
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--seed', type=int, default=20261212)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    split = json.load(open(a.split))
    rpaths, rlab, R = load_real(a.cache, a.identity_file, a.image_root, split['evaluation_ids'])
    spaths, sok, S = load_synthetic(a.shards)
    first = np.array([p.endswith('/0.png') for p in spaths]) & sok
    D_all = S[first]
    D_ids = [spaths[i].split('/')[0] for i in np.flatnonzero(first)]
    order = rng.permutation(len(D_all))
    D = D_all[order]
    D_ids = [D_ids[i] for i in order]
    sizes = sorted({min(n, len(D)) for n in a.sizes})
    taus = [(t, t * t) for t in a.tau_l2]

    # Synthetic self-checks.
    by_id = {}
    for i, p in enumerate(spaths):
        if sok[i]:
            by_id.setdefault(p.split('/')[0], {})[p.split('/')[1]] = i
    pairs = [(v['0.png'], v['1.png']) for v in by_id.values() if '0.png' in v and '1.png' in v]
    syn_mated = np.array([float(sq_dist(S[x][None], S[y][None])[0, 0]) for x, y in pairs])
    sub = D[:min(2000, len(D))]
    ss = sq_dist(sub, sub)
    np.fill_diagonal(ss, np.inf)
    syn_nn = ss.min(1)

    # Nearest synthetic distractor for every real evaluation image, per gallery size.
    nearest = {n: np.full(len(R), np.inf) for n in sizes}
    nearest_idx = np.full(len(R), -1)
    below = {(n, t2): np.zeros(len(R), np.int64) for n in sizes for _, t2 in taus}
    for s0 in range(0, len(R), 256):
        blk = sq_dist(R[s0:s0 + 256], D)
        for n in sizes:
            if n == 0:
                continue
            part = blk[:, :n]
            nearest[n][s0:s0 + 256] = part.min(1)
            for _, t2 in taus:
                below[(n, t2)][s0:s0 + 256] = (part <= t2).sum(1)
        nearest_idx[s0:s0 + 256] = blk[:, :sizes[-1]].argmin(1) if sizes[-1] > 0 else -1

    per_search = []
    for n in sizes:
        for t, t2 in taus:
            if n == 0:
                k, cnt = 0, 0
            else:
                k = int((nearest[n] <= t2).sum())
                cnt = int(below[(n, t2)].sum())
            lo, hi = wilson(k, len(R))
            # Per-distractor match probability p; zero events -> 95% one-sided upper bound 3/(searches*n).
            p_hat = cnt / (len(R) * n) if n else float('nan')
            p_up = (3.0 / (len(R) * n)) if (n and cnt == 0) else float('nan')
            per_search.append(dict(gallery_synthetic=n, tau_l2=t, real_images=len(R), searches_hitting_synthetic=k,
                                   rate=k / len(R), wilson_lo=lo, wilson_hi=hi, synthetic_pairs_within_tau=cnt,
                                   p_per_distractor=p_hat, p_upper95_if_zero=p_up))

    # Repeated enrolled / withheld splits of the real evaluation identities.
    ids = np.array(sorted(set(rlab)))
    multi = np.array([np.sum(rlab == i) >= 2 for i in ids])
    rows = []
    agg = {}
    RR = sq_dist(R, R)
    for rep in range(a.repeats):
        cand = ids[multi].copy()
        rng.shuffle(cand)
        enrolled = set(cand[:len(cand) // 2])
        g_idx = [int(np.flatnonzero(rlab == i)[0]) for i in sorted(enrolled)]
        g_lab = rlab[g_idx]
        g_set = set(g_idx)
        mated = [j for j in range(len(R)) if rlab[j] in enrolled and j not in g_set]
        nonmated = [j for j in range(len(R)) if rlab[j] not in enrolled]
        real_d = RR[:, g_idx]
        for n in sizes:
            syn_d = nearest[n] if n else np.full(len(R), np.inf)
            for t, t2 in taus:
                key = (n, t)
                c = agg.setdefault(key, dict(m=0, fn=0, r1=0, intr=0, nm=0, fp=0, fp_real=0, fp_syn=0))
                for j in mated:
                    row = real_d[j]
                    mate = row[g_lab == rlab[j]].min()
                    best_real = row.min()
                    best_real_is_mate = g_lab[int(row.argmin())] == rlab[j]
                    c['m'] += 1
                    c['fn'] += int(mate > t2)
                    top_syn = syn_d[j] < best_real
                    c['r1'] += int(best_real_is_mate and not top_syn and mate <= t2)
                    c['intr'] += int(top_syn and syn_d[j] <= t2)
                for j in nonmated:
                    hr = real_d[j].min() <= t2
                    hs = syn_d[j] <= t2
                    c['nm'] += 1
                    c['fp'] += int(hr or hs)
                    c['fp_real'] += int(hr)
                    c['fp_syn'] += int(hs)
    for (n, t), c in sorted(agg.items()):
        fl, fh = wilson(c['fp'], c['nm'])
        nl, nh = wilson(c['fn'], c['m'])
        rows.append(dict(gallery_synthetic=n, tau_l2=t, repeats=a.repeats, mated_searches=c['m'],
                         FNIR=c['fn'] / c['m'], FNIR_lo=nl, FNIR_hi=nh,
                         rank1_correct_within_tau=c['r1'] / c['m'],
                         synthetic_rank1_within_tau=c['intr'] / c['m'],
                         nonmated_searches=c['nm'], FPIR=c['fp'] / c['nm'], FPIR_lo=fl, FPIR_hi=fh,
                         FPIR_real_hits=c['fp_real'] / c['nm'], FPIR_synthetic_hits=c['fp_syn'] / c['nm']))

    def write(name, data):
        with open(os.path.join(a.out, name), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    write(f'{a.name}_per_search_synthetic.csv', per_search)
    write(f'{a.name}_split_results.csv', rows)
    nn_rows = [dict(real_image=rpaths[j], identity=rlab[j], nearest_synthetic_id=D_ids[nearest_idx[j]] if nearest_idx[j] >= 0 else '',
                    nearest_synthetic_l2=float(math.sqrt(nearest[sizes[-1]][j])) if sizes[-1] else float('nan'))
               for j in range(len(R))]
    nn_rows.sort(key=lambda r: r['nearest_synthetic_l2'])
    write(f'{a.name}_nearest_synthetic.csv', nn_rows)
    nm = RR.copy()
    nm[rlab[:, None] == rlab[None, :]] = np.inf
    q = lambda x: {k: float(np.sqrt(np.percentile(x, v))) for k, v in (('min', 0), ('p1', 1), ('median', 50))}
    summary = dict(dataset=a.name, real_eval_identities=int(len(ids)), real_eval_images=int(len(R)),
                   synthetic_distractors_available=int(len(D)), synthetic_detection_failures=int((~sok).sum()),
                   sizes=sizes, tau_l2=a.tau_l2,
                   real_nonmated_nn_l2=q(nm.min(1)),
                   real_to_synthetic_nn_l2=q(nearest[sizes[-1]]) if sizes[-1] else None,
                   synthetic_to_synthetic_nn_l2_first2000=q(syn_nn),
                   synthetic_mated_l2=dict(pairs=int(len(syn_mated)), median=float(np.sqrt(np.median(syn_mated))),
                                           share_within={str(t): float(np.mean(syn_mated <= t2)) for t, t2 in taus}),
                   synthetic_nonmated_within_tau_first2000={str(t): float(np.mean(syn_nn <= t2)) for t, t2 in taus})
    json.dump(summary, open(os.path.join(a.out, f'{a.name}_summary.json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    for r in per_search:
        print('N=%-6d tau=%.4f synthetic-hit searches %d/%d (%.3f%%, CI hi %.3f%%) pairs<=tau %d' % (
            r['gallery_synthetic'], r['tau_l2'], r['searches_hitting_synthetic'], r['real_images'], 100 * r['rate'],
            100 * r['wilson_hi'], r['synthetic_pairs_within_tau']))
    for r in rows:
        print('N=%-6d tau=%.4f FPIR %.3f%% (real %.3f%%, synth %.3f%%) FNIR %.3f%% rank1 %.3f%% synth-rank1 %.3f%%' % (
            r['gallery_synthetic'], r['tau_l2'], 100 * r['FPIR'], 100 * r['FPIR_real_hits'], 100 * r['FPIR_synthetic_hits'],
            100 * r['FNIR'], 100 * r['rank1_correct_within_tau'], 100 * r['synthetic_rank1_within_tau']))


if __name__ == '__main__':
    main()
