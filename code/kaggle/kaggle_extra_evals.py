# Kaggle — تقييمات إضافية لرد المقيّم (بدون أي تدريب)  |  المخرج: /kaggle/working/extra_evals.json
#  E1: فصل AQE عن RR على أوزان baseline (جدول 6، الاتجاهين)
#  E2: طريقة كاميرات الهدف لـ SIE: clipping مقابل α_cam=0 (جدول 6، الاتجاهين)
#  E3: نفس E2 لجدول 7 (Market→MSMT17) — اختياري، يحتاج MSMT17 + output نسخة جدول 7 كـ Input
import json, os, shutil, sys, time
T0 = time.time()
WORK, INPUT = '/kaggle/working', '/kaggle/input'
B = 1000
RUN_PERSON = True              # E3: يشتغل بس إذا لكى موديلات جدول 7 و MSMT17

# ═══════════ 1) المسارات (سريع) ═══════════
SKIP = {'bounding_box_train', 'bounding_box_test', 'query', 'gt_bbox', 'gt_query', 'train', 'test',
        'image_train', 'image_test', 'image_query', 'mask_train_v2', 'mask_test_v2'}
def scan(root, max_depth=7):
    found = {}
    for cur, dirs, files in os.walk(root):
        depth = cur[len(root):].count(os.sep)
        for d in dirs:
            found.setdefault(d, []).append(os.path.join(cur, d))
        for f in files:
            found.setdefault(f, []).append(os.path.join(cur, f))
        dirs[:] = [] if depth >= max_depth else sorted(d for d in dirs if d not in SKIP)
    return found
FOUND = scan(INPUT)
print(f'🔎 البحث خلص بـ {time.time() - T0:.1f} ثانية')

code_src = next((os.path.dirname(f) for f in sorted(FOUND.get('reid_model.py', []))
                 if 'mask_gem' not in open(f, encoding='utf-8', errors='ignore').read()), None)
assert code_src, '❌ أضف dataset كود البحث الثاني'
CODE = os.path.join(WORK, 'code_paper2'); os.makedirs(CODE, exist_ok=True)
for f in ['config.py', 'datasets.py', 'reid_model.py', 'losses.py', 'train.py', 'evaluate.py']:
    shutil.copy(os.path.join(code_src, f), CODE)
sys.path.insert(0, CODE)
for _m in ['config', 'datasets', 'reid_model', 'losses', 'train', 'evaluate']:
    sys.modules.pop(_m, None)

MARKET = next((os.path.dirname(d) for d in sorted(FOUND.get('bounding_box_train', []))
               if os.path.isdir(os.path.join(os.path.dirname(d), 'query')) and 'msmt' not in d.lower()), None)
VERI = next((os.path.dirname(f) for f in sorted(FOUND.get('test_label.xml', []))
             if os.path.isdir(os.path.join(os.path.dirname(f), 'image_test'))), None)
CITY = next((os.path.dirname(d) for d in sorted(FOUND.get('image_test', []))
             if not os.path.exists(os.path.join(os.path.dirname(d), 'test_label.xml'))
             and os.path.isdir(os.path.join(os.path.dirname(d), 'image_query'))), None)
def ckpt(name, required=True):
    p = FOUND.get(name, [])
    if required:
        assert p, f'❌ ما لكيت {name} — ارفعه ضمن dataset الموديلات'
    return p[0] if p else None
MSMT_LIST = os.path.dirname(sorted(FOUND['list_query.txt'])[0]) if FOUND.get('list_query.txt') else None
print(f'📁 الكود: {code_src}\n📁 Market: {MARKET}\n📁 VeRi: {VERI}\n📁 CityFlow: {CITY}')
assert VERI and CITY, '❌ VeRi أو CityFlow ناقص'

# ═══════════ 2) الاستيراد + CFG ═══════════
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from config import CFG
from datasets import load_reid_dataset
import reid_model as _rm
from reid_model import ReIDModel
from train import ReIDImageDataset
import evaluate as _ev
from evaluate import average_query_expansion, evaluate

CFG.output_dir = WORK
CFG.market_root, CFG.veri_root, CFG.cityflow_root = MARKET, VERI, CITY
CFG.num_workers = 4
CFG.summary()

# كاميرات الهدف قد تتجاوز حجم embedding الكاميرا → نقصّ الرقم لمداه
_orig = _rm.HierarchicalSIE.forward
def _safe(self, feat, cam_ids, scene_ids=None, cam_scale=None):
    return _orig(self, feat, cam_ids.clamp(0, self.E_cam.num_embeddings - 1), scene_ids, cam_scale)
_rm.HierarchicalSIE.forward = _safe

NAMES = ['baseline', 'Triplet', 'Circle', 'CDCL', 'SIE', 'AQEpRR']
JSON_KEY = {'Triplet': 'Triplet', 'Circle': 'Circle', 'CDCL': 'CDCL', 'SIE': 'SIE', 'AQEpRR': 'AQE+RR'}
_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
JSON_DEFAULT = lambda o: o.item() if hasattr(o, 'item') else str(o)


# ═══════════ 3) re-ranking بذاكرة قليلة (نفس خوارزمية evaluate.re_ranking بالضبط) ═══════════
def re_ranking_lowmem(qf, gf, k1=20, k2=6, lambda_value=0.3, device='cpu', chunk=256):
    qf = qf.to(device); gf = gf.to(device)
    nq, ng = qf.size(0), gf.size(0); n = nq + ng
    feats = torch.cat([qf, gf])
    original_dist = torch.cdist(feats, feats, p=2).pow_(2)
    original_dist /= original_dist.max(dim=0).values.clamp(min=1e-12)
    original_dist = original_dist.t()
    K = max(k1 + 1, k2)
    initial_rank = torch.empty(n, K, dtype=torch.long, device=device)
    for s in range(0, n, chunk):
        initial_rank[s:s + chunk] = original_dist[s:s + chunk].argsort(dim=1)[:, :K]
    V = torch.zeros(n, n, device=device)
    half = int(round(k1 / 2)) + 1
    for i in range(n):
        k1_neigh = initial_rank[i, :k1 + 1]
        back = initial_rank[k1_neigh, :k1 + 1]
        k_recip = k1_neigh[(back == i).any(dim=1)]
        expand = k_recip.clone()
        kr_np = k_recip.cpu().numpy()
        for j in k_recip:
            jn = initial_rank[j, :half]
            back_j = initial_rank[jn, :half]
            j_recip = jn[(back_j == j).any(dim=1)]
            if len(np.intersect1d(kr_np, j_recip.cpu().numpy())) > 2 / 3 * len(j_recip):
                expand = torch.cat([expand, j_recip])
        expand = torch.unique(expand)
        w = torch.exp(-original_dist[i, expand])
        V[i, expand] = w / w.sum()
    if k2 > 1:
        V_qe = torch.empty_like(V)
        for s in range(0, n, chunk):
            V_qe[s:s + chunk] = V[initial_rank[s:s + chunk, :k2]].mean(dim=1)
        V = V_qe; del V_qe
    V_g = V[nq:]
    jaccard = torch.empty(nq, ng, device=device)
    for i in range(nq):
        vi = V[i].unsqueeze(0)
        jaccard[i] = 1 - torch.minimum(vi, V_g).sum(dim=1) / (torch.maximum(vi, V_g).sum(dim=1) + 1e-12)
    final = (1 - lambda_value) * jaccard + lambda_value * original_dist[:nq, nq:]
    return final.cpu().numpy()


def re_ranking(qf, gf, k1=20, k2=6, lambda_value=0.3, device='cpu'):
    try:
        return re_ranking_lowmem(qf, gf, k1, k2, lambda_value, device='cuda')
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print('      GPU ما كفى → CPU (ذاكرة قليلة)...', flush=True)
        return re_ranking_lowmem(qf, gf, k1, k2, lambda_value, device='cpu')

_ev.re_ranking = re_ranking          # evaluate() يستخدمها بدل الأصلية


# ═══════════ 4) أدوات التقييم ═══════════
def ap_per_query(dist, q_pids, q_cams, g_pids, g_cams):
    nq = dist.shape[0]
    idx = np.argsort(dist, axis=1)
    ap = np.full(nq, np.nan); hit1 = np.full(nq, np.nan)
    for i in range(nq):
        order = idx[i]
        keep = ~((g_pids[order] == q_pids[i]) & (g_cams[order] == q_cams[i]))
        m = (g_pids[order] == q_pids[i])[keep]
        if not m.any():
            continue
        hit1[i] = float(m[0])
        ap[i] = ((m.cumsum() / (np.arange(len(m)) + 1.0)) * m).sum() / m.sum()
    return ap, hit1


def paired_bootstrap(ap_in_base, ap_in_comp, ap_x_base, ap_x_comp, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    vi = ~np.isnan(ap_in_base) & ~np.isnan(ap_in_comp)
    vx = ~np.isnan(ap_x_base) & ~np.isnan(ap_x_comp)
    di = (ap_in_comp - ap_in_base)[vi] * 100
    dx = (ap_x_comp - ap_x_base)[vx] * 100
    bi = np.array([di[rng.integers(0, len(di), len(di))].mean() for _ in range(B)])
    bx = np.array([dx[rng.integers(0, len(dx), len(dx))].mean() for _ in range(B)])
    with np.errstate(divide='ignore', invalid='ignore'):
        br = bx / bi
    pct = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    d_in, d_x = float(di.mean()), float(dx.mean())
    sigma_in = float(bi.std(ddof=1))
    return {'delta_in': d_in, 'delta_in_sigma': sigma_in, 'delta_in_ci95': pct(bi),
            'delta_cross': d_x, 'delta_cross_sigma': float(bx.std(ddof=1)),
            'delta_cross_ci95': pct(bx),
            'R': (d_x / d_in) if abs(d_in) > 1e-9 else None, 'R_ci95': pct(br),
            'admitted_3sigma': bool(abs(d_in) >= 3 * sigma_in),
            'n_queries_in': int(vi.sum()), 'n_queries_cross': int(vx.sum())}


def load_model(path, device):
    c = torch.load(path, map_location='cpu', weights_only=False)
    m = ReIDModel(num_classes=c['num_classes'], num_cameras=c['num_cameras'],
                  num_scenes=c['num_scenes'], backbone=c.get('backbone', 'vit_base_patch16_224'),
                  img_size=tuple(c['size']), pretrained=False, grad_checkpoint=False)
    m.load_state_dict(c['model'])
    return m.to(device).eval(), tuple(c['size'])


@torch.no_grad()
def feats(model, items, size, scene_map, ignore_scene, cam_scale=None):
    et = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(_M, _S)])
    ld = DataLoader(ReIDImageDataset(items, et, scene_map=scene_map), batch_size=128,
                    num_workers=CFG.num_workers)
    fs, ps, cs = [], [], []
    for imgs, pid, cam, dsid, scene in ld:
        imgs, c = imgs.to(CFG.device), cam.to(CFG.device)
        sc = None if ignore_scene else (scene.to(CFG.device) if scene.any() else None)
        f = model.extract(imgs, c, sc, cam_scale) + model.extract(torch.flip(imgs, dims=[3]), c, sc, cam_scale)
        fs.append(F.normalize(f).cpu()); ps.append(pid); cs.append(cam)
    return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()


def ap_vector(model, data, size, scene_map, ignore_scene, use_rr, cam_scale=None):
    qf, qp, qc = feats(model, data['query'], size, scene_map, ignore_scene, cam_scale)
    gf, gp, gc = feats(model, data['gallery'], size, scene_map, ignore_scene, cam_scale)
    if use_rr:
        q2, g2 = average_query_expansion(qf, gf)
        print(f'      re-ranking (N={q2.size(0) + g2.size(0)})...', flush=True)
        dist = re_ranking(q2, g2, k1=20, k2=6, lambda_value=0.3)
    else:
        dist = torch.cdist(qf, gf, p=2).pow(2).numpy()
    ap, _ = ap_per_query(dist, qp, qc, gp, gc)
    return ap



# ═══════════ 5) أدوات خاصة بالتقييمات الإضافية ═══════════
OUT = os.path.join(WORK, 'extra_evals.json')
RES = json.load(open(OUT)) if os.path.exists(OUT) else {}
def save():
    json.dump(RES, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2, default=JSON_DEFAULT)

def load_ds(n):
    if n == 'cityflow':
        return load_reid_dataset(n, root=CFG.cityflow_root, return_scene_map=True)
    return load_reid_dataset(n, root=CFG.veri_root), {}

def all_feats(model, data, size, sc_map, ignore_scene, cam_scale=None):
    qf, qp, qc = feats(model, data['query'], size, sc_map, ignore_scene, cam_scale)
    gf, gp, gc = feats(model, data['gallery'], size, sc_map, ignore_scene, cam_scale)
    return qf, qp, qc, gf, gp, gc

def ap_modes(F_, modes):
    qf, qp, qc, gf, gp, gc = F_
    out = {}
    q2, g2 = average_query_expansion(qf, gf)
    for m in modes:
        if m == 'plain':
            d = torch.cdist(qf, gf).pow(2).numpy()
        elif m == 'AQE':
            d = torch.cdist(q2, g2).pow(2).numpy()
        elif m == 'RR':
            print(f'      RR only (N={qf.size(0) + gf.size(0)})...', flush=True)
            d = re_ranking(qf, gf, k1=20, k2=6, lambda_value=0.3)
        elif m == 'AQE+RR':
            print(f'      AQE+RR (N={q2.size(0) + g2.size(0)})...', flush=True)
            d = re_ranking(q2, g2, k1=20, k2=6, lambda_value=0.3)
        out[m] = ap_per_query(d, qp, qc, gp, gc)[0]
    return out

def summarize(b_in, c_in, b_x, c_x):
    r = paired_bootstrap(b_in, c_in, b_x, c_x, B=B)
    r['mAP_in'] = [float(np.nanmean(b_in) * 100), float(np.nanmean(c_in) * 100)]
    r['mAP_cross'] = [float(np.nanmean(b_x) * 100), float(np.nanmean(c_x) * 100)]
    return r

def show(tag, r):
    R = f'{r["R"] * 100:.0f}%' if r['R'] is not None else 'n/a'
    print(f'  {tag:<26} Δin {r["delta_in"]:+6.2f} ± {r["delta_in_sigma"]:.2f}   Δcross {r["delta_cross"]:+6.2f} '
          f'[{r["delta_cross_ci95"][0]:+.2f}, {r["delta_cross_ci95"][1]:+.2f}]   R {R} '
          f'[{r["R_ci95"][0] * 100:.0f}, {r["R_ci95"][1] * 100:.0f}]%   3σ {"✓" if r["admitted_3sigma"] else "✗"}', flush=True)


# ═══════════ E1: فصل AQE عن RR (أوزان baseline نفسها) ═══════════
def run_E1(src_n, tgt_n):
    key = f'E1_postproc_{src_n}_to_{tgt_n}'
    if key in RES: print(f'⏭ {key}'); return
    print(f'\n{"#" * 60}\nE1 {src_n}→{tgt_n}: plain / AQE / RR / AQE+RR على أوزان baseline\n{"#" * 60}', flush=True)
    src, s_sc = load_ds(src_n); tgt, t_sc = load_ds(tgt_n)
    model, size = load_model(ckpt(f'retention_{src_n}_to_{tgt_n}_baseline.pt'), CFG.device)
    modes = ['plain', 'AQE', 'RR', 'AQE+RR']
    a_in = ap_modes(all_feats(model, src, size, s_sc, False), modes)
    a_x = ap_modes(all_feats(model, tgt, size, t_sc, True), modes)
    del model; torch.cuda.empty_cache()
    RES[key] = {}
    for m in ['AQE', 'RR', 'AQE+RR']:
        RES[key][m] = summarize(a_in['plain'], a_in[m], a_x['plain'], a_x[m]); show(m, RES[key][m])
    save()


# ═══════════ E2: كاميرات الهدف لـ SIE (clip مقابل α_cam=0) ═══════════
def run_E2(src_n, tgt_n):
    key = f'E2_camera_{src_n}_to_{tgt_n}'
    if key in RES: print(f'⏭ {key}'); return
    print(f'\n{"#" * 60}\nE2 {src_n}→{tgt_n}: SIE مقابل baseline، الهدف بطريقتين\n{"#" * 60}', flush=True)
    src, s_sc = load_ds(src_n); tgt, t_sc = load_ds(tgt_n)
    ap = {}
    for name in ['baseline', 'SIE']:
        model, size = load_model(ckpt(f'retention_{src_n}_to_{tgt_n}_{name}.pt'), CFG.device)
        a_in = ap_modes(all_feats(model, src, size, s_sc, False), ['plain'])['plain']
        a_clip = ap_modes(all_feats(model, tgt, size, t_sc, True, None), ['plain'])['plain']
        a_zero = ap_modes(all_feats(model, tgt, size, t_sc, True, 0.0), ['plain'])['plain']
        ap[name] = (a_in, a_clip, a_zero)
        print(f'  {name}: in {np.nanmean(a_in) * 100:.2f} | cross clip {np.nanmean(a_clip) * 100:.2f} | '
              f'cross α_cam=0 {np.nanmean(a_zero) * 100:.2f}', flush=True)
        del model; torch.cuda.empty_cache()
    RES[key] = {'clip (Table 6 rule)': summarize(ap['baseline'][0], ap['SIE'][0], ap['baseline'][1], ap['SIE'][1]),
                'alpha_cam=0': summarize(ap['baseline'][0], ap['SIE'][0], ap['baseline'][2], ap['SIE'][2])}
    for k, v in RES[key].items(): show(k, v)
    save()


# ═══════════ E3: نفس E2 لجدول 7 (Market → MSMT17) ═══════════
def run_E3():
    key = 'E3_camera_market_to_msmt17'
    if key in RES: print(f'⏭ {key}'); return
    pb, ps_ = ckpt('retention_market_to_msmt17_baseline.pt', False), ckpt('retention_market_to_msmt17_SIE.pt', False)
    if not (pb and ps_ and MSMT_LIST):
        print('\n⏭ E3: ما لكيت موديلات جدول 7 أو MSMT17 — نتخطاه'); return
    print(f'\n{"#" * 60}\nE3 Market→MSMT17: SIE مقابل baseline، MSMT17 بطريقتين\n{"#" * 60}', flush=True)
    root = MSMT_LIST
    first = open(os.path.join(root, 'list_query.txt')).readline().split()[0]
    img_dir = next((os.path.join(root, c) for c in ['test', 'mask_test_v2'] if os.path.exists(os.path.join(root, c, first))), None)
    if img_dir is None:
        img_dir = next(d for d in FOUND.get('test', []) + FOUND.get('mask_test_v2', []) if os.path.exists(os.path.join(d, first)))
    from pathlib import Path
    msmt = {}
    for split in ['query', 'gallery']:
        msmt[split] = [(os.path.join(img_dir, l.split()[0]), int(l.split()[1]), int(Path(l.split()[0]).stem.split('_')[2]), 0)
                       for l in open(os.path.join(root, f'list_{split}.txt')) if l.strip()]
    out = {}
    for name, p in [('baseline', pb), ('SIE', ps_)]:
        model, size = load_model(p, CFG.device)
        for rule, cs in [('clip', None), ('alpha_cam=0', 0.0)]:
            qf, qp, qc, gf, gp, gc = all_feats(model, msmt, size, {}, True, cs)
            aps = []
            for s in range(0, qf.size(0), 512):
                d = torch.cdist(qf[s:s + 512].to(CFG.device), gf.to(CFG.device)).pow(2).cpu().numpy()
                aps.append(ap_per_query(d, qp[s:s + 512], qc[s:s + 512], gp, gc)[0])
            out[(name, rule)] = np.concatenate(aps)
            print(f'  {name} / {rule}: MSMT17 mAP {np.nanmean(out[(name, rule)]) * 100:.2f}', flush=True)
        del model; torch.cuda.empty_cache()
    RES[key] = {}
    for rule in ['clip', 'alpha_cam=0']:
        b, c = out[('baseline', rule)], out[('SIE', rule)]
        v = ~np.isnan(b) & ~np.isnan(c); dx = (c - b)[v] * 100
        rng = np.random.default_rng(0)
        bx = np.array([dx[rng.integers(0, len(dx), len(dx))].mean() for _ in range(B)])
        RES[key][rule] = {'mAP_cross_baseline': float(np.nanmean(b) * 100), 'mAP_cross_SIE': float(np.nanmean(c) * 100),
                          'delta_cross': float(dx.mean()), 'delta_cross_sigma': float(bx.std(ddof=1)),
                          'delta_cross_ci95': [float(np.percentile(bx, 2.5)), float(np.percentile(bx, 97.5))]}
        r = RES[key][rule]
        print(f'  {rule:<12} Δcross {r["delta_cross"]:+.2f} ± {r["delta_cross_sigma"]:.2f} '
              f'[{r["delta_cross_ci95"][0]:+.2f}, {r["delta_cross_ci95"][1]:+.2f}]', flush=True)
    save()


# ═══════════ التشغيل ═══════════
run_E1('veri', 'cityflow')
run_E1('cityflow', 'veri')
run_E2('veri', 'cityflow')
run_E2('cityflow', 'veri')
if RUN_PERSON:
    run_E3()
print(f'\n✅ خلص بـ {(time.time() - T0) / 3600:.1f} ساعة — نزّل extra_evals.json من Output')
