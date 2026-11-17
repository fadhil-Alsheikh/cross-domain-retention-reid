# جدول 7 — Market-1501 → MSMT17 على Kaggle  |  المخرج: /kaggle/working/retention_market_to_msmt17.json
import glob, json, math, os, random, shutil, sys, time
from pathlib import Path

T0 = time.time()
TIME_LIMIT_H = 11.0            # يوقف قبل حد Kaggle (12 ساعة) حتى ينحفظ المخرج
SIZE = (256, 128)
EPOCHS = 20
SEED = 42
SAVE_MODELS = True             # لازم True لصف AQE+RR
SKIP_RR = False
PAPER_MARKET_ID_ONLY = 74.85
WORK = '/kaggle/working'
INPUT = '/kaggle/input'
os.makedirs(WORK, exist_ok=True)

# (الاسم, λ_tri, λ_cir, λ_cdcl, SIE)
CONFIGS = [
    ('baseline', 0.0, 0.0, 0.0, False),
    ('Triplet',  1.5, 0.0, 0.0, False),
    ('Circle',   0.0, 0.5, 0.0, False),
    ('CDCL',     0.0, 0.0, 0.5, False),
    ('SIE',      0.0, 0.0, 0.0, True),
]

# ═══════════ 1) المسارات (سريع: ما يدخل مجلدات الصور) ═══════════
SKIP = {'bounding_box_train', 'bounding_box_test', 'query', 'gt_bbox', 'gt_query',
        'train', 'test', 'mask_train_v2', 'mask_test_v2'}

def scan(root, max_depth=6):
    found = {}
    for cur, dirs, files in os.walk(root):
        depth = cur[len(root):].count(os.sep)
        for d in dirs:
            found.setdefault(d, []).append(os.path.join(cur, d))
        for f in files:
            found.setdefault(f, []).append(os.path.join(cur, f))
        dirs[:] = [] if depth >= max_depth else sorted(d for d in dirs if d not in SKIP)
    return found

t = time.time()
FOUND = scan(INPUT)
print(f'🔎 البحث بالمسارات خلص بـ {time.time() - t:.1f} ثانية')

# كود البحث الثاني: أول reid_model.py بدون mask_gem (يتجاهل كود البحث الثالث)
code_src = None
for _f in sorted(FOUND.get('reid_model.py', [])):
    if 'mask_gem' not in open(_f, encoding='utf-8', errors='ignore').read():
        code_src = os.path.dirname(_f); break
assert code_src, '❌ ارفع paper2_code_for_kaggle.zip كـ Kaggle dataset وأضفه كـ Input'
CODE = os.path.join(WORK, 'code_paper2')
os.makedirs(CODE, exist_ok=True)
for f in ['config.py', 'datasets.py', 'reid_model.py', 'losses.py', 'train.py', 'evaluate.py']:
    shutil.copy(os.path.join(code_src, f), CODE)
sys.path.insert(0, CODE)
for _m in ['config', 'datasets', 'reid_model', 'losses', 'train', 'evaluate']:
    sys.modules.pop(_m, None)
print(f'📁 الكود:   {code_src}')

MARKET = None
for d in sorted(FOUND.get('bounding_box_train', [])):
    root = os.path.dirname(d)
    if os.path.isdir(os.path.join(root, 'query')) and 'msmt' not in root.lower():
        MARKET = root; break
assert MARKET, '❌ ما لكيت Market-1501'
print(f'📁 Market:  {MARKET}')

MSMT_LIST, MSMT_MKT = None, None
if FOUND.get('list_query.txt'):
    MSMT_LIST = os.path.dirname(sorted(FOUND['list_query.txt'])[0])
else:
    for d in sorted(FOUND.get('bounding_box_test', [])):
        if 'msmt' in d.lower():
            MSMT_MKT = os.path.dirname(d); break
assert MSMT_LIST or MSMT_MKT, '❌ ما لكيت MSMT17'
print(f'📁 MSMT17:  {MSMT_LIST or MSMT_MKT}')

PART = os.path.join(WORK, 'market_to_msmt17_partial.json')
if not os.path.exists(PART) and FOUND.get('market_to_msmt17_partial.json'):
    prev = FOUND['market_to_msmt17_partial.json'][0]
    shutil.copy(prev, PART); print(f'↩️  استكمال من: {prev}')

# ═══════════ 2) الاستيراد + ضبط CFG ═══════════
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
from train import (ReIDImageDataset, PKSampler, train_transform,
                   build_optimizer, build_scheduler, train_one_epoch)
from evaluate import average_query_expansion, re_ranking

CFG.output_dir = WORK
CFG.market_root = MARKET
CFG.batch_p, CFG.batch_k, CFG.accum_steps = 4, 4, 6      # نفس الـ 4060
CFG.batch_size = 16
CFG.grad_checkpoint = True
CFG.num_workers = 4
CFG.summary()

# MSMT17 فيه 15 كاميرا و embedding الكاميرا بحجم Market → نقصّ الرقم لمداه
_orig_sie = _rm.HierarchicalSIE.forward
def _safe_sie(self, feat, cam_ids, scene_ids=None, cam_scale=None):
    return _orig_sie(self, feat, cam_ids.clamp(0, self.E_cam.num_embeddings - 1),
                     scene_ids, cam_scale)
_rm.HierarchicalSIE.forward = _safe_sie

# ═══════════ 3) الداتا ═══════════
def load_msmt17():
    if MSMT_LIST:
        root = MSMT_LIST
        first = open(os.path.join(root, 'list_query.txt')).readline().split()[0]
        img_dir = None
        for cand in ['test', 'mask_test_v2', 'MSMT17_V1/test', 'MSMT17_V2/mask_test_v2']:
            if os.path.exists(os.path.join(root, cand, first)):
                img_dir = os.path.join(root, cand); break
        if img_dir is None:
            for d in FOUND.get('test', []) + FOUND.get('mask_test_v2', []):
                if os.path.exists(os.path.join(d, first)):
                    img_dir = d; break
        assert img_dir, f'❌ ما لكيت صور MSMT17 ({first})'
        out = {}
        for split in ['query', 'gallery']:
            items = []
            for line in open(os.path.join(root, f'list_{split}.txt')):
                if not line.strip():
                    continue
                rel, pid = line.split()
                cam = int(Path(rel).stem.split('_')[2])
                items.append((os.path.join(img_dir, rel), int(pid), cam, 0))
            out[split] = items
        return out
    d = datasets.load_market(MSMT_MKT)
    return {'query': d['query'], 'gallery': d['gallery']}

market = datasets.load_market(MARKET)
msmt = load_msmt17()
n_cls = max(x[1] for x in market['train']) + 1
n_cam = max(x[2] for x in market['train']) + 1
print(f'Market train {len(market["train"])} / {n_cls} IDs | query {len(market["query"])} | gallery {len(market["gallery"])}')
print(f'MSMT17 query {len(msmt["query"])} | gallery {len(msmt["gallery"])} '
      f'| cams {len({x[2] for x in msmt["query"]})}   (المتوقع 11,659 / 82,161 / 15)')
print(f'⏱ التحضير خلص بـ {(time.time() - T0) / 60:.1f} دقيقة', flush=True)

# ═══════════ 4) التقييم ═══════════
_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def ap_per_query(dist, q_pids, q_cams, g_pids, g_cams):
    idx = np.argsort(dist, axis=1)
    ap = np.full(dist.shape[0], np.nan); h1 = np.full(dist.shape[0], np.nan)
    for i in range(dist.shape[0]):
        o = idx[i]
        keep = ~((g_pids[o] == q_pids[i]) & (g_cams[o] == q_cams[i]))
        m = (g_pids[o] == q_pids[i])[keep]
        if not m.any():
            continue
        h1[i] = float(m[0])
        ap[i] = ((m.cumsum() / (np.arange(len(m)) + 1.0)) * m).sum() / m.sum()
    return ap, h1

@torch.no_grad()
def extract_feats(model, items, cam_scale=None):
    et = T.Compose([T.Resize(SIZE, interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(_M, _S)])
    ld = DataLoader(ReIDImageDataset(items, et, scene_map={}), batch_size=256,
                    num_workers=CFG.num_workers, pin_memory=True)
    model.eval()
    fs, ps, cs = [], [], []
    for imgs, pid, cam, dsid, scene in ld:
        imgs, c = imgs.to(CFG.device, non_blocking=True), cam.to(CFG.device)
        with torch.autocast('cuda', dtype=CFG.amp_dtype):
            f = model.extract(imgs, c, None, cam_scale) + \
                model.extract(torch.flip(imgs, dims=[3]), c, None, cam_scale)
        fs.append(F.normalize(f.float()).cpu()); ps.append(pid); cs.append(cam)
    return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()

def evaluate_map(model, data, rr=False, cross=False):
    cs = 0.0 if cross else None            # α_cam=0 على كاميرات الهدف غير المرئية
    qf, qp, qc = extract_feats(model, data['query'], cs)
    gf, gp, gc = extract_feats(model, data['gallery'], cs)
    if rr:
        q2, g2 = average_query_expansion(qf, gf)
        try:
            print(f'    re-ranking على GPU (N={q2.size(0) + g2.size(0)})...')
            dist = re_ranking(q2, g2, k1=20, k2=6, lambda_value=0.3, device='cuda')
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print('    GPU ما كفى → CPU...')
            dist = re_ranking(q2, g2, k1=20, k2=6, lambda_value=0.3, device='cpu')
        if torch.is_tensor(dist):
            dist = dist.cpu().numpy()
        ap, h1 = ap_per_query(dist, qp, qc, gp, gc)
    else:
        aps, hs = [], []
        for s in range(0, qf.size(0), 512):
            d = torch.cdist(qf[s:s + 512].to(CFG.device), gf.to(CFG.device)).pow(2).cpu().numpy()
            a, h = ap_per_query(d, qp[s:s + 512], qc[s:s + 512], gp, gc)
            aps.append(a); hs.append(h)
        ap, h1 = np.concatenate(aps), np.concatenate(hs)
    return float(np.nanmean(ap) * 100), float(np.nanmean(h1) * 100)

# ═══════════ 5) التدريب ═══════════
def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_config(l_tri, l_cir, l_cdcl, use_sie):
    set_seed(SEED)
    items = market['train']
    loader = DataLoader(ReIDImageDataset(items, train_transform(SIZE)),
                        batch_sampler=PKSampler(items, P=CFG.batch_p, K=CFG.batch_k, seed=SEED),
                        num_workers=CFG.num_workers, pin_memory=True)
    model = ReIDModel(num_classes=n_cls, num_cameras=n_cam if use_sie else 1, num_scenes=0,
                      backbone='vit_base_patch16_224', img_size=SIZE, pretrained=True,
                      grad_checkpoint=True, feat_dropout=CFG.feat_dropout).to(CFG.device)
    crit = ReIDLoss(lambda_tri=l_tri, lambda_cir=l_cir, lambda_cdcl=l_cdcl).to(CFG.device)
    opt = build_optimizer(model, CFG)
    CFG.epochs = EPOCHS
    CFG.restart_epoch = None
    sched = build_scheduler(opt, math.ceil(len(loader) / CFG.accum_steps), CFG)
    scaler = None if CFG.use_bf16 else torch.amp.GradScaler('cuda')
    for ep in range(EPOCHS):
        t = time.time()
        train_one_epoch(model, loader, crit, opt, sched, scaler, CFG, ep)
        print(f'    epoch {ep + 1}/{EPOCHS}  ({(time.time() - t) / 60:.1f} min)', flush=True)
    return model

# ═══════════ 6) الحلقة الرئيسية ═══════════
raw = json.load(open(PART, encoding='utf-8')) if os.path.exists(PART) else {}
def save_partial():
    json.dump(raw, open(PART, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

for name, l_tri, l_cir, l_cdcl, use_sie in CONFIGS:
    if name in raw:
        print(f'⏭  {name}: موجود (in={raw[name]["in"]:.2f}, cross={raw[name]["cross"]:.2f})')
        continue
    hours = (time.time() - T0) / 3600
    if hours > TIME_LIMIT_H - 1.3:
        print(f'⏸  وقفنا عند {hours:.1f} ساعة. أضف هذا الـ output كـ input لنسخة جديدة وشغّل مرة ثانية.')
        break
    print(f'\n{"=" * 60}\n▶ {name}  (tri={l_tri}, cir={l_cir}, cdcl={l_cdcl}, SIE={use_sie})   [{hours:.1f} h]\n{"=" * 60}', flush=True)
    model = train_config(l_tri, l_cir, l_cdcl, use_sie)
    m_in, r1_in = evaluate_map(model, market)
    m_x, r1_x = evaluate_map(model, msmt, cross=True)
    raw[name] = {'in': m_in, 'in_r1': r1_in, 'cross': m_x, 'cross_r1': r1_x}
    print(f'  ✅ {name}: Market mAP={m_in:.2f} R1={r1_in:.2f} | MSMT17 mAP={m_x:.2f} R1={r1_x:.2f}')
    if name == 'baseline':
        print(f'  🔎 فحص: ID only بجدول 4 = {PAPER_MARKET_ID_ONLY:.2f} | الآن = {m_in:.2f} (فرق {m_in - PAPER_MARKET_ID_ONLY:+.2f})')
    save_partial()
    if SAVE_MODELS:
        torch.save({'model': model.state_dict(), 'config': name, 'size': SIZE,
                    'num_classes': n_cls, 'num_cameras': n_cam if use_sie else 1,
                    'num_scenes': 0, 'backbone': 'vit_base_patch16_224'},
                   os.path.join(WORK, f'retention_market_to_msmt17_{name}.pt'))
    del model
    torch.cuda.empty_cache()

# ── AQE+RR بالأخير على أوزان baseline (حتى لو فشل ما نخسر بقية النتائج)
base_pt = os.path.join(WORK, 'retention_market_to_msmt17_baseline.pt')
if not os.path.exists(base_pt):
    _p = FOUND.get('retention_market_to_msmt17_baseline.pt', [])
    base_pt = _p[0] if _p else base_pt
if (not SKIP_RR and 'AQE+RR' not in raw and os.path.exists(base_pt)
        and (time.time() - T0) / 3600 < TIME_LIMIT_H - 1.0):
    print('\n▶ AQE+RR على Market (نفس أوزان baseline)...', flush=True)
    try:
        ck = torch.load(base_pt, map_location='cpu', weights_only=False)
        model = ReIDModel(num_classes=n_cls, num_cameras=1, num_scenes=0,
                          backbone='vit_base_patch16_224', img_size=SIZE,
                          pretrained=False, grad_checkpoint=False).to(CFG.device)
        model.load_state_dict(ck['model'])
        m_rr, r1_rr = evaluate_map(model, market, rr=True)
        raw['AQE+RR'] = {'in': m_rr, 'in_r1': r1_rr, 'cross': None, 'cross_r1': None}
        save_partial()
        print(f'  ✅ AQE+RR: Market mAP={m_rr:.2f} R1={r1_rr:.2f} | MSMT17 n/a')
        del model; torch.cuda.empty_cache()
    except (MemoryError, RuntimeError) as e:
        print(f'  ⚠️ AQE+RR فشل ({type(e).__name__}) — صفه يبقى فارغ وبقية الجدول سليمة.')

# ═══════════ 7) جدول 7 → JSON ═══════════
if 'baseline' in raw:
    b_in, b_x = raw['baseline']['in'], raw['baseline']['cross']
    table = {'source': 'market1501', 'target': 'msmt17', 'seed': SEED, 'size': list(SIZE),
             'epochs': EPOCHS, 'gpu': torch.cuda.get_device_name(0),
             'precision': 'bf16' if CFG.use_bf16 else 'fp16',
             'batch': f'{CFG.batch_p}x{CFG.batch_k} x accum {CFG.accum_steps}',
             'rerank': '20/6/0.3 (Market only; n/a on MSMT17)',
             'msmt17_cam_scale': 0.0,
             'baseline_in': round(b_in, 2), 'baseline_cross': round(b_x, 2),
             'baseline_in_r1': round(raw['baseline']['in_r1'], 2),
             'baseline_cross_r1': round(raw['baseline']['cross_r1'], 2),
             'complete': all(n in raw for n, *_ in CONFIGS) and ('AQE+RR' in raw or SKIP_RR),
             'components': {}}
    print(f'\n{"=" * 60}\nجدول 7 — Market-1501 → MSMT17   (baseline in={b_in:.2f}, cross={b_x:.2f})')
    print(f'{"Component":<10}{"Δ_in":>9}{"Δ_cross":>10}{"R":>9}')
    for name in ['Triplet', 'Circle', 'CDCL', 'SIE', 'AQE+RR']:
        if name not in raw:
            print(f'{name:<10}{"—":>9}{"—":>10}{"—":>9}'); continue
        d_in = raw[name]['in'] - b_in
        d_x = None if raw[name]['cross'] is None else raw[name]['cross'] - b_x
        R = d_x / d_in * 100 if (d_x is not None and abs(d_in) >= 0.1) else None
        print(f'{name:<10}{d_in:>+9.2f}' + (f'{d_x:>+10.2f}' if d_x is not None else f'{"n/a":>10}')
              + (f'{R:>8.0f}%' if R is not None else f'{"n/a":>9}'))
        table['components'][name] = {
            'delta_in': round(d_in, 2),
            'delta_cross': None if d_x is None else round(d_x, 2),
            'R_pct': None if R is None else round(R, 1),
            'mAP_in': round(raw[name]['in'], 2), 'R1_in': round(raw[name]['in_r1'], 2),
            'mAP_cross': None if raw[name]['cross'] is None else round(raw[name]['cross'], 2),
            'R1_cross': None if raw[name]['cross_r1'] is None else round(raw[name]['cross_r1'], 2)}
    out = os.path.join(WORK, 'retention_market_to_msmt17.json')
    json.dump(table, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\n💾 {out}   (complete={table["complete"]})')
print(f'⏱ الوقت الكلي: {(time.time() - T0) / 3600:.2f} ساعة')
