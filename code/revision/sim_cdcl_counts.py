"""sim_cdcl_counts.py - batch statistics of the CDCL-fast term (editor comment 1). No GPU, labels only.
For one epoch of the seeded samplers used in the paper (P=4 identities x K=4 images = 16 per physical batch):
  N   samples per physical batch
  A   eligible anchors (an image of the same identity from another camera is in the batch)
  n_p identity-camera proxies in the batch
  computed = N * n_p        anchor-proxy similarities computed before masking
  used     = sum over eligible anchors of (n_p - proxies on the anchor's own camera)   after masking
Run from D:\\1paper\\code:
  python sim_cdcl_counts.py --veri-root D:\\1paper\\VeRi --cityflow-root D:\\1paper\\cityflow_reid_train490
"""
import argparse, json
import numpy as np
from datasets import load_reid_dataset
from train import PKSampler
from train_cda_ablation import JointPKSampler, _offset_items

ap = argparse.ArgumentParser()
ap.add_argument('--veri-root', required=True)
ap.add_argument('--cityflow-root', required=True)
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
P, K = 4, 4

def batch_stats(items, sampler, dom=None):
    rows = []
    for idx in sampler:
        pid = np.array([items[i][1] for i in idx]); cam = np.array([items[i][2] for i in idx])
        if dom is not None:
            d = np.array([items[i][3] for i in idx]); keep = d == dom; pid, cam = pid[keep], cam[keep]
        keys = sorted(set(zip(pid.tolist(), cam.tolist())))
        pp = np.array([k[0] for k in keys]); pc = np.array([k[1] for k in keys]); n_p = len(keys)
        A = 0; used = 0
        for p, c in zip(pid, cam):
            if ((pp == p) & (pc != c)).any():
                A += 1; used += int((pc != c).sum())
        rows.append((len(pid), A, n_p, len(pid) * n_p, used))
    r = np.array(rows, dtype=float)
    out = {}
    for j, name in enumerate(['N', 'A', 'n_p', 'computed', 'used']):
        out[name] = {'mean': round(float(r[:, j].mean()), 2), 'min': int(r[:, j].min()), 'max': int(r[:, j].max())}
    out['batches'] = len(rows)
    out['anchors_without_cross_camera_positive_pct'] = round(100 * (1 - r[:, 1].sum() / r[:, 0].sum()), 2)
    return out

veri = load_reid_dataset('veri', dsid=0, root=a.veri_root)
cf = load_reid_dataset('cityflow', dsid=1, root=a.cityflow_root)
res = {'P': P, 'K': K, 'seed': a.seed}
for name, d in [('veri', veri), ('cityflow', cf)]:
    s = PKSampler(d['train'], P=P, K=K, seed=a.seed)
    res[name] = batch_stats(d['train'], s)
    print(name, json.dumps(res[name]), flush=True)
n_cls_v = max(x[1] for x in veri['train']) + 1; n_cam_v = max(x[2] for x in veri['train']) + 1
merged = veri['train'] + _offset_items(cf['train'], n_cls_v, n_cam_v)
for key, dom in [('joint_whole_batch', None), ('joint_veri_part', 0), ('joint_cityflow_part', 1)]:
    s = JointPKSampler(merged, P=P, K=K, seed=a.seed, mode='balanced')
    res[key] = batch_stats(merged, s, dom)
    print(key, json.dumps(res[key]), flush=True)
json.dump(res, open('sim_cdcl_counts.json', 'w'), indent=2)
print('saved sim_cdcl_counts.json')
