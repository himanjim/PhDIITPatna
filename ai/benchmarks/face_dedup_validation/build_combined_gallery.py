"""Pool the real evaluation identities of Color FERET, CASIA-FaceV5 and PGU-Face into one gallery.

The output is an embedding cache, an identity file and a split file in the formats
read by distractor_scale_eval.py, so that the combined real gallery can be searched
with or without synthetic distractors. Identities are prefixed with the dataset name
(feret_, casia_, pgu_) so that labels from different datasets cannot collide.

* Color FERET and CASIA-FaceV5 contribute only their evaluation identities; the
  calibration identities that fixed the threshold are left out.
* PGU-Face was not used for calibration, so all subjects are included except those
  passed with --exclude-pgu (by default 206, whose two images are byte-identical to
  those of subject 125). Only the conditions present in the PGU cache are used
  (condition 1, clean, and condition 3, beard/stubble); the clean image sorts first
  and is therefore the enrolment image.
"""
import argparse
import json
import os

import numpy as np


def rel_map(cache, root):
    d = np.load(cache, allow_pickle=True)
    root = os.path.normpath(root)
    out = {}
    for p, e in zip(d['paths'], d['embeddings']):
        p = os.path.normpath(str(p))
        if p.startswith(root + os.sep):
            out[p[len(root) + 1:].replace(os.sep, '/')] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    for name in ('feret', 'casia'):
        ap.add_argument(f'--{name}-cache', required=True)
        ap.add_argument(f'--{name}-identity-file', required=True)
        ap.add_argument(f'--{name}-image-root', required=True)
        ap.add_argument(f'--{name}-split', required=True)
    ap.add_argument('--pgu-cache', required=True)
    ap.add_argument('--pgu-image-root', required=True)
    ap.add_argument('--exclude-pgu', nargs='*', default=['206'])
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    paths, emb, lines, ids = [], [], [], []

    def add(prefix, m, entries):
        n = 0
        for rel, ident in entries:
            if rel in m:
                paths.append(f'/combined/{prefix}/{rel}')
                emb.append(m[rel])
                lines.append(f'{prefix}/{rel} {prefix}_{ident}')
                ids.append(f'{prefix}_{ident}')
                n += 1
        print(f'{prefix}: {n} images')

    for name in ('feret', 'casia'):
        m = rel_map(getattr(a, f'{name}_cache'), getattr(a, f'{name}_image_root'))
        ev = set(json.load(open(getattr(a, f'{name}_split')))['evaluation_ids'])
        entries = []
        with open(getattr(a, f'{name}_identity_file')) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) == 2 and parts[1] in ev:
                    entries.append((parts[0], parts[1]))
        add(name, m, entries)

    m = rel_map(a.pgu_cache, a.pgu_image_root)
    excluded = set(a.exclude_pgu)
    pgu_lines = [f'{rel} {rel.split("/")[0]}' for rel in m]
    with open(os.path.join(a.out_dir, 'pgu_identity.txt'), 'w') as fh:
        fh.write(''.join(x + '\n' for x in pgu_lines))
    add('pgu', m, [(x.split()[0], x.split()[1]) for x in pgu_lines if x.split()[1] not in excluded])

    np.savez(os.path.join(a.out_dir, 'combined_cache.npz'), paths=np.array(paths, dtype=object),
             embeddings=np.array(emb, np.float32))
    with open(os.path.join(a.out_dir, 'combined_identity.txt'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    split = {'evaluation_ids': sorted(set(ids)), 'calibration_ids': [],
             'note': 'Color FERET and CASIA-FaceV5 evaluation identities; PGU-Face subjects except '
                     + (', '.join(sorted(excluded)) or 'none')}
    json.dump(split, open(os.path.join(a.out_dir, 'combined_split.json'), 'w'), indent=2)
    print(f'identities {len(set(ids))}, images {len(paths)}')


if __name__ == '__main__':
    main()
