# Revision 2 — Market-1501 → MSMT17 (Table 7) per seed + Market-1501 official protocol (Table 4, seed 42)
# Kaggle, GPU T4, ONE cell, "Save & Run All (Commit)".   Outputs: /kaggle/working/person_seed{SEED}_*.json / .npy / .pt
# R1-2: official Market protocol (junk pid = -1 removed from the gallery) for every configuration
# R1-5: one session per seed (SEED = 42, 43, 44)
# R1-6: paired bootstrap + 3-sigma rule for person transfer, interval for Spearman rho
import glob, json, math, os, random, shutil, sys, time
from pathlib import Path

T0 = time.time()
SEED = 42                      # ← change to 43, then 44 (one Kaggle session each)
TABLE4 = (SEED == 42)          # cumulative Market ablation under the official protocol (Table 4), seed 42 only
TIME_LIMIT_H = 11.0
SIZE = (256, 128)
EPOCHS = 20
B = 1000
WORK = '/kaggle/working'
INPUT = '/kaggle/input'
TAG = f'person_seed{SEED}'
os.makedirs(WORK, exist_ok=True)

# (name, λ_tri, λ_cir, λ_cdcl, SIE)  — isolated components (Table 7)
ISOLATED = [
    ('baseline', 0.0, 0.0, 0.0, False),
    ('Triplet',  1.5, 0.0, 0.0, False),
    ('Circle',   0.0, 0.5, 0.0, False),
    ('CDCL',     0.0, 0.0, 0.5, False),
    ('SIE',      0.0, 0.0, 0.0, True),
]
# cumulative chain of Table 4 (Market column): ID only = baseline, +Triplet = Triplet (reused)
CUMULATIVE = [
    ('cum_Circle', 1.5, 0.5, 0.0, False),
    ('cum_HSIE',   1.5, 0.5, 0.0, True),
]

# ═══════════ 1) paths (fast scan, skips image folders) ═══════════
SKIP = {'bounding_box_train', 'bounding_box_test', 'query', 'gt_bbox', 'gt_query',
        'train', 'test', 'mask_train_v2', 'mask_test_v2', 'image_train', 'image_test', 'image_query'}
def scan(root, max_depth=6):
    found = {}
    for cur, dirs, files in os.walk(root):
        depth = cur[len(root):].count(os.sep)
        for d in dirs: found.setdefault(d, []).append(os.path.join(cur, d))
        for f in files: found.setdefault(f, []).append(os.path.join(cur, f))
        dirs[:] = [] if depth >= max_depth else sorted(d for d in dirs if d not in SKIP)
    return found
FOUND = scan(INPUT)

code_src = None
for _f in sorted(FOUND.get('reid_model.py', [])):
    if 'mask_gem' not in open(_f, encoding='utf-8', errors='ignore').read():
        code_src = os.path.dirname(_f); break
assert code_src, 'add the paper-2 code dataset (paper2_code_for_kaggle.zip) as Input'
CODE = os.path.join(WORK, 'code_paper2'); os.makedirs(CODE, exist_ok=True)
for f in ['config.py', 'datasets.py', 'reid_model.py', 'losses.py', 'train.py', 'evaluate.py']:
    shutil.copy(os.path.join(code_src, f), CODE)
sys.path.insert(0, CODE)
for _m in ['config', 'datasets', 'reid_model', 'losses', 'train', 'evaluate']: sys.modules.pop(_m, None)

MARKET = None
for d in sorted(FOUND.get('bounding_box_train', [])):
    root = os.path.dirname(d)
    if os.path.isdir(os.path.join(root, 'query')) and 'msmt' not in root.lower():
        MARKET = root; break
assert MARKET, 'Market-1501 not found'
MSMT_LIST, MSMT_MKT = None, None
if FOUND.get('list_query.txt'):
    MSMT_LIST = os.path.dirname(sorted(FOUND['list_query.txt'])[0])
else:
    for d in sorted(FOUND.get('bounding_box_test', [])):
        if 'msmt' in d.lower(): MSMT_MKT = os.path.dirname(d); break
assert MSMT_LIST or MSMT_MKT, 'MSMT17 not found'
print(f'code {code_src}\nMarket {MARKET}\nMSMT17 {MSMT_LIST or MSMT_MKT}')

# resume: copy outputs of an earlier session of the same seed if given as Input
for f in glob.glob(os.path.join(INPUT, '**', f'{TAG}_*'), recursive=True):
    dst = os.path.join(WORK, os.path.basename(f))
    if not os.path.exists(dst): shutil.copy(f, dst); print('resume <-', f)

# ═══════════ 2) imports + CFG ═══════════
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from config import CFG
import datasets
import reid_model as _rm
from reid_model import ReIDModel
from losses import ReIDLoss
from train import (ReIDImageDataset, PKSampler, train_transform, build_optimizer, build_scheduler, train_one_epoch)
from evaluate import average_query_expansion

CFG.output_dir = WORK; CFG.market_root = MARKET
CFG.batch_p, CFG.batch_k, CFG.accum_steps = 4, 4, 6
CFG.batch_size = 16; CFG.grad_checkpoint = True; CFG.num_workers = 4
CFG.summary()
_orig_sie = _rm.HierarchicalSIE.forward
def _safe_sie(self, feat, cam_ids, scene_ids=None, cam_scale=None):
    return _orig_sie(self, feat, cam_ids.clamp(0, self.E_cam.num_embeddings - 1), scene_ids, cam_scale)
_rm.HierarchicalSIE.forward = _safe_sie

# ═══════════ 3) data ═══════════
def load_msmt17():
    if MSMT_LIST:
        root = MSMT_LIST
        first = open(os.path.join(root, 'list_query.txt')).readline().split()[0]
        img_dir = None
        for cand in ['test', 'mask_test_v2', 'MSMT17_V1/test', 'MSMT17_V2/mask_test_v2']:
            if os.path.exists(os.path.join(root, cand, first)): img_dir = os.path.join(root, cand); break
        if img_dir is None:
            for d in FOUND.get('test', []) + FOUND.get('mask_test_v2', []):
                if os.path.exists(os.path.join(d, first)): img_dir = d; break
        assert img_dir, 'MSMT17 images not found'
        out = {}
        for split in ['query', 'gallery']:
            items = []
            for line in open(os.path.join(root, f'list_{split}.txt')):
                if not line.strip(): continue
                rel, pid = line.split()
                items.append((os.path.join(img_dir, rel), int(pid), int(Path(rel).stem.split('_')[2]), 0))
            out[split] = items
        return out
    d = datasets.load_market(MSMT_MKT); return {'query': d['query'], 'gallery': d['gallery']}

market = datasets.load_market(MARKET)
market_official = {'query': market['query'], 'gallery': [g for g in market['gallery'] if g[1] != -1]}
msmt = load_msmt17()
n_cls = max(x[1] for x in market['train']) + 1
n_cam = max(x[2] for x in market['train']) + 1
print(f'Market train {len(market["train"])}/{n_cls} ids | query {len(market["query"])} | gallery {len(market["gallery"])} '
      f'(official {len(market_official["gallery"])}, junk removed {len(market["gallery"]) - len(market_official["gallery"])})')
print(f'MSMT17 query {len(msmt["query"])} | gallery {len(msmt["gallery"])}')

# ═══════════ 4) evaluation ═══════════
_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
def ap_per_query(dist, q_pids, q_cams, g_pids, g_cams):
    idx = np.argsort(dist, axis=1)
    ap = np.full(dist.shape[0], np.nan); h1 = np.full(dist.shape[0], np.nan)
    for i in range(dist.shape[0]):
        o = idx[i]
        keep = ~((g_pids[o] == q_pids[i]) & (g_cams[o] == q_cams[i]))
        m = (g_pids[o] == q_pids[i])[keep]
        if not m.any(): continue
        h1[i] = float(m[0]); ap[i] = ((m.cumsum() / (np.arange(len(m)) + 1.0)) * m).sum() / m.sum()
    return ap, h1

@torch.no_grad()
def extract_feats(model, items, cam_scale=None):
    et = T.Compose([T.Resize(SIZE, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(_M, _S)])
    ld = DataLoader(ReIDImageDataset(items, et, scene_map={}), batch_size=256, num_workers=CFG.num_workers, pin_memory=True)
    model.eval(); fs, ps, cs = [], [], []
    for imgs, pid, cam, dsid, scene in ld:
        imgs, c = imgs.to(CFG.device, non_blocking=True), cam.to(CFG.device)
        with torch.autocast('cuda', dtype=CFG.amp_dtype):
            f = model.extract(imgs, c, None, cam_scale) + model.extract(torch.flip(imgs, dims=[3]), c, None, cam_scale)
        fs.append(F.normalize(f.float()).cpu()); ps.append(pid); cs.append(cam)
    return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()

def re_ranking_lowmem(qf, gf, k1, k2, lambda_value, device='cuda', chunk=256):
    """identical to evaluate.re_ranking (max diff 1.5e-7), O(N^2) memory in two N x N matrices"""
    qf = qf.to(device); gf = gf.to(device); nq, ng = qf.size(0), gf.size(0); n = nq + ng
    feats = torch.cat([qf, gf]); od = torch.cdist(feats, feats).pow_(2)
    od /= od.max(dim=0).values.clamp(min=1e-12); od = od.t()
    K = max(k1 + 1, k2); ir = torch.empty(n, K, dtype=torch.long, device=device)
    for s in range(0, n, chunk): ir[s:s + chunk] = od[s:s + chunk].argsort(dim=1)[:, :K]
    V = torch.zeros(n, n, device=device); half = int(round(k1 / 2)) + 1
    for i in range(n):
        kn = ir[i, :k1 + 1]; kr = kn[(ir[kn, :k1 + 1] == i).any(dim=1)]; ex = kr.clone(); krn = kr.cpu().numpy()
        for j in kr:
            jn = ir[j, :half]; jr = jn[(ir[jn, :half] == j).any(dim=1)]
            if len(np.intersect1d(krn, jr.cpu().numpy())) > 2 / 3 * len(jr): ex = torch.cat([ex, jr])
        ex = torch.unique(ex); w = torch.exp(-od[i, ex]); V[i, ex] = w / w.sum()
    if k2 > 1:
        Vq = torch.empty_like(V)
        for s in range(0, n, chunk): Vq[s:s + chunk] = V[ir[s:s + chunk, :k2]].mean(dim=1)
        V = Vq; del Vq
    Vg = V[nq:]; jac = torch.empty(nq, ng, device=device)
    for i in range(nq):
        vi = V[i].unsqueeze(0); jac[i] = 1 - torch.minimum(vi, Vg).sum(1) / (torch.maximum(vi, Vg).sum(1) + 1e-12)
    return ((1 - lambda_value) * jac + lambda_value * od[:nq, nq:]).cpu().numpy()

def eval_modes(model, data, modes, cross=False, rr_params=(20, 6, 0.3)):
    cs = 0.0 if cross else None
    qf, qp, qc = extract_feats(model, data['query'], cs); gf, gp, gc = extract_feats(model, data['gallery'], cs)
    out = {}
    for m in modes:
        if m == 'plain':
            aps, hs = [], []
            for s in range(0, qf.size(0), 512):
                d = torch.cdist(qf[s:s + 512].to(CFG.device), gf.to(CFG.device)).pow(2).cpu().numpy()
                a, h = ap_per_query(d, qp[s:s + 512], qc[s:s + 512], gp, gc); aps.append(a); hs.append(h)
            out[m] = (np.concatenate(aps), np.concatenate(hs)); continue
        q, g = (average_query_expansion(qf, gf) if m in ('aqe', 'aqe_rr') else (qf, gf))
        if m == 'aqe':
            d = torch.cdist(q, g).pow(2).numpy()
        else:
            print(f'    re-ranking {rr_params} (N={q.size(0) + g.size(0)})...', flush=True)
            try: d = re_ranking_lowmem(q, g, *rr_params, device='cuda')
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); d = re_ranking_lowmem(q, g, *rr_params, device='cpu')
        out[m] = ap_per_query(d, qp, qc, gp, gc)
    return out

def paired_bootstrap(a_in_b, a_in_c, a_x_b=None, a_x_c=None, seed=0):
    rng = np.random.default_rng(seed)
    vi = ~np.isnan(a_in_b) & ~np.isnan(a_in_c); di = (a_in_c - a_in_b)[vi] * 100
    bi = np.array([di[rng.integers(0, len(di), len(di))].mean() for _ in range(B)])
    pct = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    r = {'delta_in': float(di.mean()), 'delta_in_sigma': float(bi.std(ddof=1)), 'delta_in_ci95': pct(bi)}
    r['admitted_3sigma'] = bool(abs(r['delta_in']) >= 3 * r['delta_in_sigma'] and abs(r['delta_in']) >= 0.1)
    if a_x_b is not None:
        vx = ~np.isnan(a_x_b) & ~np.isnan(a_x_c); dx = (a_x_c - a_x_b)[vx] * 100
        bx = np.array([dx[rng.integers(0, len(dx), len(dx))].mean() for _ in range(B)])
        with np.errstate(divide='ignore', invalid='ignore'): br = bx / bi
        r.update({'delta_cross': float(dx.mean()), 'delta_cross_sigma': float(bx.std(ddof=1)), 'delta_cross_ci95': pct(bx),
                  'R': float(dx.mean() / di.mean()) if abs(di.mean()) > 1e-9 else None, 'R_ci95': pct(br)})
    return r

# ═══════════ 5) training ═══════════
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def train_config(l_tri, l_cir, l_cdcl, use_sie):
    set_seed(SEED); items = market['train']
    loader = DataLoader(ReIDImageDataset(items, train_transform(SIZE)),
                        batch_sampler=PKSampler(items, P=CFG.batch_p, K=CFG.batch_k, seed=SEED),
                        num_workers=CFG.num_workers, pin_memory=True)
    model = ReIDModel(num_classes=n_cls, num_cameras=n_cam if use_sie else 1, num_scenes=0,
                      backbone='vit_base_patch16_224', img_size=SIZE, pretrained=True,
                      grad_checkpoint=True, feat_dropout=CFG.feat_dropout).to(CFG.device)
    crit = ReIDLoss(lambda_tri=l_tri, lambda_cir=l_cir, lambda_cdcl=l_cdcl).to(CFG.device)
    opt = build_optimizer(model, CFG); CFG.epochs = EPOCHS; CFG.restart_epoch = None
    sched = build_scheduler(opt, math.ceil(len(loader) / CFG.accum_steps), CFG)
    scaler = None if CFG.use_bf16 else torch.amp.GradScaler('cuda')
    for ep in range(EPOCHS):
        t = time.time(); train_one_epoch(model, loader, crit, opt, sched, scaler, CFG, ep)
        print(f'    epoch {ep + 1}/{EPOCHS} ({(time.time() - t) / 60:.1f} min)', flush=True)
    return model

def load_model(path, use_sie):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = ReIDModel(num_classes=n_cls, num_cameras=n_cam if use_sie else 1, num_scenes=0, backbone='vit_base_patch16_224',
                  img_size=SIZE, pretrained=False, grad_checkpoint=False).to(CFG.device)
    m.load_state_dict(ck['model']); return m

def npy(name): return os.path.join(WORK, f'{TAG}_ap_{name}.npy')
def pt(name): return os.path.join(WORK, f'{TAG}_{name}.pt')

# ═══════════ 6) main loop ═══════════
PART = os.path.join(WORK, f'{TAG}_partial.json')
raw = json.load(open(PART)) if os.path.exists(PART) else {}
def save(): json.dump(raw, open(PART, 'w'), indent=2)
def hours(): return (time.time() - T0) / 3600

todo = ISOLATED + (CUMULATIVE if TABLE4 else [])
for name, l_tri, l_cir, l_cdcl, use_sie in todo:
    if name in raw: print(f'skip {name} (done)'); continue
    if hours() > TIME_LIMIT_H - 1.2:
        print(f'stopping at {hours():.1f} h: add this output as Input to a new session and run again'); break
    print(f'\n{"=" * 60}\n{name} (tri={l_tri}, cir={l_cir}, cdcl={l_cdcl}, SIE={use_sie}) seed {SEED} [{hours():.1f} h]', flush=True)
    model = load_model(pt(name), use_sie) if os.path.exists(pt(name)) else train_config(l_tri, l_cir, l_cdcl, use_sie)
    if not os.path.exists(pt(name)):
        torch.save({'model': model.state_dict(), 'config': name, 'seed': SEED, 'size': SIZE, 'num_classes': n_cls,
                    'num_cameras': n_cam if use_sie else 1, 'num_scenes': 0, 'backbone': 'vit_base_patch16_224'}, pt(name))
    rec = {}
    a = eval_modes(model, market_official, ['plain']); np.save(npy(f'{name}_market_official'), a['plain'][0])
    rec['market_official'] = {'mAP': float(np.nanmean(a['plain'][0]) * 100), 'R1': float(np.nanmean(a['plain'][1]) * 100)}
    a = eval_modes(model, market, ['plain'])
    rec['market_junk_kept'] = {'mAP': float(np.nanmean(a['plain'][0]) * 100), 'R1': float(np.nanmean(a['plain'][1]) * 100)}
    if name in dict((c[0], 1) for c in ISOLATED):
        a = eval_modes(model, msmt, ['plain'], cross=True); np.save(npy(f'{name}_msmt17'), a['plain'][0])
        rec['msmt17'] = {'mAP': float(np.nanmean(a['plain'][0]) * 100), 'R1': float(np.nanmean(a['plain'][1]) * 100)}
    raw[name] = rec; save(); print(f'  {name}: {rec}', flush=True)
    del model; torch.cuda.empty_cache()

# post-processing on the same baseline weights, Market official (retention RR 20/6/0.3)
if 'baseline' in raw and 'baseline_pp' not in raw and hours() < TIME_LIMIT_H - 1.0:
    model = load_model(pt('baseline'), False)
    a = eval_modes(model, market_official, ['aqe', 'rr', 'aqe_rr'])
    raw['baseline_pp'] = {}
    for m, (ap, h1) in a.items():
        np.save(npy(f'baseline_{m}_market_official'), ap)
        raw['baseline_pp'][m] = {'mAP': float(np.nanmean(ap) * 100), 'R1': float(np.nanmean(h1) * 100)}
    save(); print('  baseline post-processing (official):', raw['baseline_pp']); del model; torch.cuda.empty_cache()
# Table 4 last row: AQE + RR (25/9/0.25) on the full cumulative model, Market official
if TABLE4 and 'cum_HSIE' in raw and 'cum_HSIE_pp' not in raw and hours() < TIME_LIMIT_H - 1.0:
    model = load_model(pt('cum_HSIE'), True)
    ap, h1 = eval_modes(model, market_official, ['aqe_rr'], rr_params=(25, 9, 0.25))['aqe_rr']
    raw['cum_HSIE_pp'] = {'mAP': float(np.nanmean(ap) * 100), 'R1': float(np.nanmean(h1) * 100)}
    save(); print('  Table 4 +AQE+RR (official):', raw['cum_HSIE_pp']); del model; torch.cuda.empty_cache()

# ═══════════ 7) Table 7 (bootstrap) + Table 4 → JSON ═══════════
L = lambda n: np.load(npy(n))
res = {'seed': SEED, 'protocol': 'Market official (junk pid=-1 removed); MSMT17 without re-ranking, alpha_cam=0',
       'gpu': torch.cuda.get_device_name(0), 'B': B, 'raw': raw, 'table7': {}}
if all(c[0] in raw for c in ISOLATED):
    comps = ['Triplet', 'Circle', 'CDCL', 'SIE']
    for c in comps:
        res['table7'][c] = paired_bootstrap(L('baseline_market_official'), L(f'{c}_market_official'),
                                            L('baseline_msmt17'), L(f'{c}_msmt17'))
    if 'baseline_pp' in raw:
        for m in ['aqe', 'rr', 'aqe_rr']:
            res['table7'][f'baseline_{m}'] = paired_bootstrap(L('baseline_market_official'), L(f'baseline_{m}_market_official'))
    # Spearman rho between the in-domain and cross-dataset orderings, with a query-bootstrap interval
    def rho(a, b):
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float('nan')
    din = np.stack([(L(f'{c}_market_official') - L('baseline_market_official')) for c in comps])
    dx = np.stack([(L(f'{c}_msmt17') - L('baseline_msmt17')) for c in comps])
    point = rho(np.nanmean(din, 1), np.nanmean(dx, 1)); rng = np.random.default_rng(1); bs = []
    for _ in range(B):
        ii = rng.integers(0, din.shape[1], din.shape[1]); jj = rng.integers(0, dx.shape[1], dx.shape[1])
        bs.append(rho(np.nanmean(din[:, ii], 1), np.nanmean(dx[:, jj], 1)))
    res['spearman_rho'] = {'point': point, 'ci95': [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                           'components': comps}
    print(f'\nTable 7 (seed {SEED}, Market official):')
    for c, r in res['table7'].items():
        Rt = f"{r['R'] * 100:.0f}% [{r['R_ci95'][0] * 100:.0f}, {r['R_ci95'][1] * 100:.0f}]" if r.get('R') is not None and r['admitted_3sigma'] else 'n.r.'
        dxs = f"{r['delta_cross']:+.2f}" if 'delta_cross' in r else 'n/a'
        print(f"  {c:<16} d_in {r['delta_in']:+.2f} ± {r['delta_in_sigma']:.2f}  d_cross {dxs}  R {Rt}  3σ {r['admitted_3sigma']}")
    print(f"  Spearman rho = {point:+.2f}  95% CI {res['spearman_rho']['ci95']}")
if TABLE4 and all(k in raw for k in ['baseline', 'Triplet', 'cum_Circle', 'cum_HSIE']):
    chain = [('ID only (CosFace)', 'baseline'), ('+ Triplet', 'Triplet'), ('+ Circle', 'cum_Circle'), ('+ H-SIE', 'cum_HSIE')]
    res['table4_market_official'] = {lab: raw[k]['market_official'] for lab, k in chain}
    if 'cum_HSIE_pp' in raw: res['table4_market_official']['+ AQE + RR'] = raw['cum_HSIE_pp']
    print('\nTable 4, Market-1501 official:'); [print(f'  {k:<20} {v}') for k, v in res['table4_market_official'].items()]
out = os.path.join(WORK, f'{TAG}_results.json'); json.dump(res, open(out, 'w'), indent=2)
print(f'\nsaved {out}   total {hours():.2f} h')
