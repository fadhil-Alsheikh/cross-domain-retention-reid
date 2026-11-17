# Kaggle — جدول 6 (bootstrap σ و CI95) + Market بالبروتوكول الرسمي  |  المخرجات بـ /kaggle/working
import json, os, shutil, sys, time
T0 = time.time()
WORK, INPUT = '/kaggle/working', '/kaggle/input'
B = 1000
RUN_VERI_TO_CITYFLOW = False   # خلص سابقاً (النتائج محفوظة من الشاشة) — True لو تريد ملف json إله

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
def ckpt(name):
    p = FOUND.get(name, [])
    assert p, f'❌ ما لكيت {name} — ارفعه ضمن dataset الموديلات'
    return p[0]
print(f'📁 الكود: {code_src}\n📁 Market: {MARKET}\n📁 VeRi: {VERI}\n📁 CityFlow: {CITY}')
assert MARKET and VERI and CITY, '❌ وحدة من الداتاسيتات ناقصة'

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


# ═══════════ 5) Bootstrap لجدول 6 ═══════════
def run_bootstrap(source, target):
    out_path = os.path.join(WORK, f'bootstrap_{source}_to_{target}.json')
    if os.path.exists(out_path):
        print(f'⏭  {out_path} موجود — نتخطاه'); return
    t0 = time.time()
    roots = {'veri': CFG.veri_root, 'cityflow': CFG.cityflow_root}
    def load_ds(n):
        if n == 'cityflow':
            return load_reid_dataset(n, root=roots[n], return_scene_map=True)
        return load_reid_dataset(n, root=roots[n]), {}
    src, src_sc = load_ds(source)
    tgt, tgt_sc = load_ds(target)
    ref = json.load(open(ckpt(f'retention_{source}_to_{target}.json'), encoding='utf-8'))
    ref_map = {'baseline': (ref['baseline_in'], ref['baseline_cross'])}
    for n, k in JSON_KEY.items():
        ref_map[n] = (ref['components'][k]['mAP_in'], ref['components'][k]['mAP_cross'])
    print(f'\n{"#" * 60}\n{source}→{target}: مصدر {len(src["query"])}/{len(src["gallery"])}، '
          f'هدف {len(tgt["query"])}/{len(tgt["gallery"])}\n{"#" * 60}')
    aps, check = {}, {}
    for name in NAMES:
        print(f'\n▶ {name}  [{(time.time() - T0) / 60:.0f} min]', flush=True)
        model, size = load_model(ckpt(f'retention_{source}_to_{target}_{name}.pt'), CFG.device)
        rr = (name == 'AQEpRR')
        ap_in = ap_vector(model, src, size, src_sc, False, rr)
        ap_x = ap_vector(model, tgt, size, tgt_sc, True, rr)
        m_in, m_x = float(np.nanmean(ap_in) * 100), float(np.nanmean(ap_x) * 100)
        r_in, r_x = ref_map[name]
        if name == 'SIE' and abs(m_x - r_x) > 0.3:
            print(f'    cross={m_x:.2f} ≠ جدول 6 ({r_x:.2f}) → نجرّب α_cam=0')
            ap_x0 = ap_vector(model, tgt, size, tgt_sc, True, rr, cam_scale=0.0)
            m_x0 = float(np.nanmean(ap_x0) * 100)
            if abs(m_x0 - r_x) < abs(m_x - r_x):
                ap_x, m_x = ap_x0, m_x0
        aps[name] = (ap_in, ap_x)
        ok = bool(abs(m_in - r_in) <= 0.3 and abs(m_x - r_x) <= 0.3)
        check[name] = {'mAP_in': round(m_in, 2), 'mAP_cross': round(m_x, 2),
                       'table6_in': r_in, 'table6_cross': r_x, 'match': ok}
        print(f'    in={m_in:.2f} (جدول 6: {r_in:.2f})   cross={m_x:.2f} (جدول 6: {r_x:.2f})   '
              + ('✅ مطابق' if ok else '⚠️ مختلف'), flush=True)
        if name == 'baseline':
            print('    + AQE+RR على نفس أوزان baseline...', flush=True)
            aps['AQE+RR (same weights)'] = (ap_vector(model, src, size, src_sc, False, True),
                                            ap_vector(model, tgt, size, tgt_sc, True, True))
        del model; torch.cuda.empty_cache()
    base_in, base_x = aps['baseline']
    out = {'source': source, 'target': target, 'B': B, 'consistency_with_table6': check, 'components': {}}
    print(f'\n{"Component":<24}{"Δ_in ± σ":>16}{"95% CI Δ_in":>20}{"Δ_cross":>9}'
          f'{"95% CI Δ_cross":>20}{"R":>7}{"95% CI R":>18}  3σ')
    ci = lambda v: f'[{v[0]:+.2f}, {v[1]:+.2f}]'
    for name in ['Triplet', 'Circle', 'CDCL', 'SIE', 'AQEpRR', 'AQE+RR (same weights)']:
        r = paired_bootstrap(base_in, aps[name][0], base_x, aps[name][1], B=B)
        out['components'][name] = r
        rr = f'{r["R"] * 100:.0f}%' if r['R'] is not None else 'n/a'
        cir = f'[{r["R_ci95"][0] * 100:.0f}, {r["R_ci95"][1] * 100:.0f}]%'
        print(f'{name:<24}{r["delta_in"]:+8.2f} ± {r["delta_in_sigma"]:4.2f}{ci(r["delta_in_ci95"]):>20}'
              f'{r["delta_cross"]:+9.2f}{ci(r["delta_cross_ci95"]):>20}{rr:>7}{cir:>18}  '
              + ('✓' if r['admitted_3sigma'] else '✗'))
    json.dump(out, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2, default=JSON_DEFAULT)
    print(f'💾 {out_path}   ({(time.time() - t0) / 60:.0f} min)', flush=True)


# ═══════════ 6) Market بالبروتوكول الرسمي ═══════════
def run_market_official():
    out_path = os.path.join(WORK, 'market_official_eval.json')
    if os.path.exists(out_path):
        print(f'⏭  {out_path} موجود — نتخطاه'); return
    data = load_reid_dataset('market', root=CFG.market_root)
    c = torch.load(ckpt('market_BEST.pt'), map_location='cpu', weights_only=False)
    sd = c['model']
    n_cam = sd['sie.E_cam.weight'].shape[0] if 'sie.E_cam.weight' in sd else max(x[2] for x in data['train']) + 1
    n_cls = c.get('num_classes', max(x[1] for x in data['train']) + 1)
    model = ReIDModel(num_classes=n_cls, num_cameras=n_cam, num_scenes=0,
                      backbone=c.get('backbone', 'vit_base_patch16_224'),
                      img_size=(256, 128), pretrained=False, grad_checkpoint=False)
    model.load_state_dict(sd); model.to(CFG.device).eval()
    size = (256, 128)
    et = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(_M, _S)])
    r16 = lambda v: int(round(v / 16) * 16)
    tta = [size, (r16(size[0] * .875), r16(size[1] * .875)), (r16(size[0] * 1.125), r16(size[1] * 1.125))]
    part = out_path + '.partial'
    out = json.load(open(part)) if os.path.exists(part) else {}
    for name, gallery in [('junk_kept (as in paper)', data['gallery']),
                          ('official (junk pid=-1 removed)', [g for g in data['gallery'] if g[1] != -1])]:
        if name in out:
            print(f'⏭  Market {name}: موجود'); continue
        print(f'\n=== Market {name}: gallery={len(gallery)}  [{(time.time() - T0) / 60:.0f} min] ===', flush=True)
        ql = DataLoader(ReIDImageDataset(data['query'], et), batch_size=128, num_workers=CFG.num_workers)
        gl = DataLoader(ReIDImageDataset(gallery, et), batch_size=128, num_workers=CFG.num_workers)
        r = evaluate(model, ql, gl, CFG.device, use_aqe=True, use_rerank=True, tta_sizes=tta,
                     rr_k1=25, rr_k2=9, rr_lambda=0.25, rerank_gpu_limit=30000)
        out[name] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in r.items()}
        json.dump(out, open(part, 'w'), indent=2, default=JSON_DEFAULT)
    json.dump(out, open(out_path, 'w'), indent=2, default=JSON_DEFAULT)
    print(json.dumps(out, indent=2)); print(f'💾 {out_path}')


# ═══════════ 7) التشغيل ═══════════
if RUN_VERI_TO_CITYFLOW:
    run_bootstrap('veri', 'cityflow')
run_bootstrap('cityflow', 'veri')      # يتخطاه لو ملفه موجود
run_market_official()
print(f'\n✅ خلص الكل بـ {(time.time() - T0) / 3600:.1f} ساعة — نزّل ملفات json من Output')
