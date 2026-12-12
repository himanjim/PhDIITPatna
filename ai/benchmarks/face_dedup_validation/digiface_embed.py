"""Embed DigiFace-1M (part 2) synthetic faces with the raccoon_l pipeline, resumably.

DigiFace ships 112x112 crops that are close to, but not exactly in, the ArcFace
5-point alignment. Each crop is therefore upscaled x2, padded to 320x320 and
passed through the same detect -> norm_crop -> w600k_r50 path as real images.
Image 0 of every identity is a distractor; image 1 is also embedded for the
first --mated-ids identities as a synthetic same-person check. Work is written
as shards so that the job can be resumed after an interruption.
"""
import argparse, os, time, zipfile
import cv2, numpy as np
from insightface.app import FaceAnalysis
from insightface.utils import face_align

def load_crop(z, name):
    return cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)

def canvas(crop):
    big = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(big, 48, 48, 48, 48, cv2.BORDER_CONSTANT, value=(127, 127, 127))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--first-id', type=int, default=100000)
    ap.add_argument('--n-ids', type=int, default=33333)
    ap.add_argument('--mated-ids', type=int, default=1000)
    ap.add_argument('--shard', type=int, default=500)
    ap.add_argument('--time-budget', type=float, default=160.0)
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for i in range(a.first_id, a.first_id + a.n_ids):
        jobs.append(f'{i}/0.png')
        if i < a.first_id + a.mated_ids:
            jobs.append(f'{i}/1.png')
    shards = [jobs[k:k + a.shard] for k in range(0, len(jobs), a.shard)]
    todo = [k for k in range(len(shards)) if not os.path.exists(os.path.join(a.out, f'shard_{k:04d}.npz'))]
    todo = todo[a.worker::a.workers]
    print(f'shards {len(shards)} remaining for this worker {len(todo)}', flush=True)
    if not todo:
        return
    app = FaceAnalysis(name='raccoon_l', allowed_modules=['detection', 'recognition'],
                       providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=-1, det_size=(320, 320))
    det, rec = app.models['detection'], app.models['recognition']
    z = zipfile.ZipFile(a.zip)
    done = 0
    for k in todo:
        if time.time() - t0 > a.time_budget:
            break
        names, aligned, status = shards[k], [], []
        for n in names:
            img = canvas(load_crop(z, n))
            bboxes, kpss = det.detect(img, max_num=0, metric='default')
            if bboxes.shape[0] == 0:
                status.append('no_face'); aligned.append(None); continue
            j = int(np.argmax((bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])))
            aligned.append(face_align.norm_crop(img, landmark=kpss[j], image_size=112)); status.append('ok')
        ok = [x for x in aligned if x is not None]
        emb = np.zeros((len(names), 512), np.float32)
        if ok:
            e = np.concatenate([rec.get_feat(ok[s:s + 64]) for s in range(0, len(ok), 64)])
            e /= np.linalg.norm(e, axis=1, keepdims=True)
            emb[[i for i, s in enumerate(status) if s == 'ok']] = e
        tmp = os.path.join(a.out, f'shard_{k:04d}.tmp.npz')
        np.savez(tmp, paths=np.array(names, dtype=object), status=np.array(status, dtype=object), embeddings=emb)
        os.replace(tmp, os.path.join(a.out, f'shard_{k:04d}.npz'))
        done += 1
    print(f'wrote {done} shards in {time.time() - t0:.0f}s', flush=True)

if __name__ == '__main__':
    main()
