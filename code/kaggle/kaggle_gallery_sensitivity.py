# Revision 2 (R2-4) — sensitivity of test-time post-processing to gallery size and distractors
# Kaggle, GPU T4, ONE cell, "Save & Run All (Commit)". Evaluation only, Table 6 baseline weights (seed 42).
# Inputs: paper-2 code dataset, VeRi-776, CityFlow test dataset (image_query / image_test), models dataset
#         with retention_veri_to_cityflow_baseline.pt and retention_cityflow_to_veri_baseline.pt
# Output: /kaggle/working/gallery_sensitivity.json
#   CityFlow → VeRi : VeRi gallery + 0 / 2,500 / 5,000 / 10,000 distractors from VeRi image_train (identities disjoint from the test set)
#   VeRi → CityFlow : CityFlow gallery subsampled to 25 / 50 / 75 / 100 % of the images of every identity (at least one kept)
import glob, json, os, random, shutil, sys, time
T0 = time.time()
WORK, INPUT = '/kaggle/working', '/kaggle/input'
DISTRACTORS = [0, 2500, 5000, 10000]
FRACTIONS = [0.25, 0.5, 0.75, 1.0]
DRAW_SEED = 0
SIZE = (448, 224)
RR = (20, 6, 0.3)

SKIP = {'image_train', 'image_test', 'image_query', 'bounding_box_train', 'bounding_box_test', 'query'}
def scan(root, max_depth=7):
    found = {}
    for cur, dirs, files in os.walk(root):
        depth = cur[len(root):].count(os.sep)
        for d in dirs: found.setdefault(d, []).append(os.path.join(cur, d))
        for f in files: found.setdefault(f, []).append(os.path.join(cur, f))
        dirs[:] = [] if depth >= max_depth else sorted(d for d in dirs if d not in SKIP)
    return found
FOUND = scan(INPUT)
code_src = next(os.path.dirname(f) for f in sorted(FOUND.get('reid_model.py', []))
                if 'mask_gem' not in open(f, encoding='utf-8', errors='ignore').read())
CODE = os.path.join(WORK, 'code_paper2'); os.makedirs(CODE, exist_ok=True)
for f in ['config.py', 'datasets.py', 'reid_model.py', 'losses.py', 'train.py', 'evaluate.py']:
    shutil.copy(os.path.join(code_src, f), CODE)
sys.path.insert(0, CODE)
VERI = next(os.path.dirname(f) for f in FOUND['test_label.xml'])
CITY = next(os.path.dirname(d) for d in FOUND['image_query'] if os.path.isdir(os.path.join(os.path.dirname(d), 'image_test'))
            and 'veri' not in d.lower())
def ckpt(name): return sorted(FOUND[name])[0]
M_V2C, M_C2V = ckpt('retention_veri_to_cityflow_baseline.pt'), ckpt('retention_cityflow_to_veri_baseline.pt')
print('VeRi', VERI, '\nCityFlow', CITY, '\nmodels', M_V2C, M_C2V)

import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from config import CFG
import datasets, reid_model as _rm
from reid_model import ReIDModel
from train import ReIDImageDataset
from evaluate import average_query_expansion
CFG.num_workers = 4
_orig = _rm.HierarchicalSIE.forward
_rm.HierarchicalSIE.forward = lambda self, f, c, s=None, cs=None: _orig(self, f, c.clamp(0, self.E_cam.num_embeddings - 1), s, cs)

veri = datasets.load_veri(VERI)
cf, cf_scene = datasets.load_reid_dataset('cityflow', root=CITY, return_scene_map=True)
print(f"VeRi q/g/train {len(veri['query'])}/{len(veri['gallery'])}/{len(veri['train'])} | CityFlow q/g {len(cf['query'])}/{len(cf['gallery'])}")
# distractors: VeRi training images, re-labelled with negative ids so they never match a query
rng = random.Random(DRAW_SEED)
pool = list(veri['train']); rng.shuffle(pool)
distractor_pool = [(p, -1000 - i, cam, d) for i, (p, pid, cam, d) in enumerate(pool[:max(DISTRACTORS)])]

_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
def load(path):
    c = torch.load(path, map_location='cpu', weights_only=False)
    m = ReIDModel(num_classes=c['num_classes'], num_cameras=c['num_cameras'], num_scenes=c['num_scenes'],
                  backbone=c.get('backbone', 'vit_base_patch16_224'), img_size=tuple(c['size']), pretrained=False, grad_checkpoint=False)
    m.load_state_dict(c['model']); return m.to(CFG.device).eval()
@torch.no_grad()
def feats(model, items, scene_map, cam_scale):
    et = T.Compose([T.Resize(SIZE, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(_M, _S)])
    fs, ps, cs = [], [], []
    for imgs, pid, cam, dsid, scene in DataLoader(ReIDImageDataset(items, et, scene_map=scene_map), batch_size=128, num_workers=4):
        imgs, c = imgs.to(CFG.device), cam.to(CFG.device)
        sc = None if cam_scale is not None else (scene.to(CFG.device) if scene.any() else None)
        f = model.extract(imgs, c, sc, cam_scale) + model.extract(torch.flip(imgs, dims=[3]), c, sc, cam_scale)
        fs.append(F.normalize(f.float()).cpu()); ps.append(pid); cs.append(cam)
    return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()
def mAP(dist, qp, qc, gp, gc):
    idx = np.argsort(dist, axis=1); ap = []
    for i in range(dist.shape[0]):
        o = idx[i]; keep = ~((gp[o] == qp[i]) & (gc[o] == qc[i])); m = (gp[o] == qp[i])[keep]
        if m.any(): ap.append(((m.cumsum() / (np.arange(len(m)) + 1.0)) * m).sum() / m.sum())
    return float(np.mean(ap) * 100)
def rr_lowmem(qf, gf, k1, k2, lam, device='cuda', chunk=256):
    qf, gf = qf.to(device), gf.to(device); nq, ng = qf.size(0), gf.size(0); n = nq + ng
    X = torch.cat([qf, gf]); od = torch.cdist(X, X).pow_(2); od /= od.max(dim=0).values.clamp(min=1e-12); od = od.t()
    K = max(k1 + 1, k2); ir = torch.empty(n, K, dtype=torch.long, device=device)
    for s in range(0, n, chunk): ir[s:s + chunk] = od[s:s + chunk].argsort(dim=1)[:, :K]
    V = torch.zeros(n, n, device=device); half = int(round(k1 / 2)) + 1
    for i in range(n):
        kn = ir[i, :k1 + 1]; kr = kn[(ir[kn, :k1 + 1] == i).any(dim=1)]; ex = kr.clone(); krn = kr.cpu().numpy()
        for j in kr:
            jn = ir[j, :half]; jr = jn[(ir[jn, :half] == j).any(dim=1)]
            if len(np.intersect1d(krn, jr.cpu().numpy())) > 2 / 3 * len(jr): ex = torch.cat([ex, jr])
        ex = torch.unique(ex); w = torch.exp(-od[i, ex]); V[i, ex] = w / w.sum()
    Vq = torch.empty_like(V)
    for s in range(0, n, chunk): Vq[s:s + chunk] = V[ir[s:s + chunk, :k2]].mean(dim=1)
    V = Vq; Vg = V[nq:]; jac = torch.empty(nq, ng, device=device)
    for i in range(nq):
        vi = V[i].unsqueeze(0); jac[i] = 1 - torch.minimum(vi, Vg).sum(1) / (torch.maximum(vi, Vg).sum(1) + 1e-12)
    return ((1 - lam) * jac + lam * od[:nq, nq:]).cpu().numpy()
def four_modes(qf, qp, qc, gf, gp, gc):
    out = {'plain': mAP(torch.cdist(qf, gf).pow(2).numpy(), qp, qc, gp, gc)}
    q2, g2 = average_query_expansion(qf, gf)
    out['aqe'] = mAP(torch.cdist(q2, g2).pow(2).numpy(), qp, qc, gp, gc)
    for m, (a, b) in [('rr', (qf, gf)), ('aqe_rr', (q2, g2))]:
        try: d = rr_lowmem(a, b, *RR)
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); d = rr_lowmem(a, b, *RR, device='cpu')
        out[m] = mAP(d, qp, qc, gp, gc)
    return out
def retention(src, tgt):
    r = {}
    for m in ['aqe', 'rr', 'aqe_rr']:
        din, dx = src[m] - src['plain'], tgt[m] - tgt['plain']
        r[m] = {'delta_in': din, 'delta_cross': dx, 'R': dx / din if abs(din) > 1e-9 else None}
    return r

res = {'rr_params': RR, 'draw_seed': DRAW_SEED}
# ── CityFlow → VeRi : distractors ──
model = load(M_C2V)
s_q = feats(model, cf['query'], cf_scene, None); s_g = feats(model, cf['gallery'], cf_scene, None)
src = four_modes(*s_q, *s_g); print('CF→VeRi source (CityFlow):', src, flush=True)
t_q = feats(model, veri['query'], {}, 0.0); t_g = feats(model, veri['gallery'], {}, 0.0)
t_d = feats(model, distractor_pool, {}, 0.0)
res['cityflow_to_veri'] = {'source': src, 'levels': {}}
for n in DISTRACTORS:
    gf = torch.cat([t_g[0], t_d[0][:n]]); gp = np.concatenate([t_g[1], t_d[1][:n]]); gc = np.concatenate([t_g[2], t_d[2][:n]])
    tgt = four_modes(t_q[0], t_q[1], t_q[2], gf, gp, gc)
    res['cityflow_to_veri']['levels'][str(n)] = {'gallery_size': int(len(gp)), 'target': tgt, 'retention': retention(src, tgt)}
    print(f'  +{n} distractors (gallery {len(gp)}): {tgt}  R_rr={res["cityflow_to_veri"]["levels"][str(n)]["retention"]["rr"]["R"]:.2f}', flush=True)
    json.dump(res, open(os.path.join(WORK, 'gallery_sensitivity.json'), 'w'), indent=2)
del model; torch.cuda.empty_cache()
# ── VeRi → CityFlow : gallery subsampling ──
model = load(M_V2C)
s_q = feats(model, veri['query'], {}, None); s_g = feats(model, veri['gallery'], {}, None)
src = four_modes(*s_q, *s_g); print('VeRi→CF source (VeRi):', src, flush=True)
t_q = feats(model, cf['query'], cf_scene, 0.0); t_g = feats(model, cf['gallery'], cf_scene, 0.0)
res['veri_to_cityflow'] = {'source': src, 'levels': {}}
by_id = {}
for k, p in enumerate(t_g[1]): by_id.setdefault(int(p), []).append(k)
for f in FRACTIONS:
    r = random.Random(DRAW_SEED); keep = []
    for p, ks in by_id.items():
        ks = ks[:]; r.shuffle(ks); keep += ks[:max(1, round(f * len(ks)))]
    keep = np.array(sorted(keep))
    tgt = four_modes(t_q[0], t_q[1], t_q[2], t_g[0][keep], t_g[1][keep], t_g[2][keep])
    res['veri_to_cityflow']['levels'][str(f)] = {'gallery_size': int(len(keep)), 'target': tgt, 'retention': retention(src, tgt)}
    print(f'  {int(f * 100)}% gallery ({len(keep)}): {tgt}  R_rr={res["veri_to_cityflow"]["levels"][str(f)]["retention"]["rr"]["R"]:.2f}', flush=True)
    json.dump(res, open(os.path.join(WORK, 'gallery_sensitivity.json'), 'w'), indent=2)
print(f'saved gallery_sensitivity.json   total {(time.time() - T0) / 3600:.2f} h')
