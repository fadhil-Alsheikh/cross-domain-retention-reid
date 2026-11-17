"""
run_table6_seeds.py — جدول 6 بعدة بذور (ملاحظة المحكم 1 رقم 5، والمحكم 2 رقم 2)
====================================================================================
لكل بذرة واتجاه:
  1) يدرّب 5 موديلات معزولة: baseline, Triplet, Circle, CDCL, SIE
     (ما ندرّب AQE+RR كموديل منفصل: المقارنة الأساسية صارت على نفس أوزان baseline،
      ملاحظة المحكم 1 رقم 1)
  2) يقيّم كل موديل: المصدر بكاميراته المعروفة، والهدف بـ α_cam = 0 (القاعدة الموحّدة)
  3) على أوزان baseline نفسها: AQE فقط، RR فقط، AQE+RR
  4) يحفظ AP لكل query (ملفات .npy، ملاحظة المحكم 1 رقم 10) + bootstrap مزدوج لكل مكوّن

يستأنف تلقائياً: أي موديل محفوظ مسبقاً ما يتدرّب من جديد.
بذرة 42: إذا حطيت موديلات جدول 6 الأصلية بنفس المجلد (بدون _seed42 بالاسم)، يقيّمها بس.

التشغيل (من نفس مجلد كود الورقة: config.py, datasets.py, reid_model.py ...):
    python run_table6_seeds.py --source veri     --target cityflow --seed 43
    python run_table6_seeds.py --source veri     --target cityflow --seed 44
    python run_table6_seeds.py --source cityflow --target veri     --seed 43
    python run_table6_seeds.py --source cityflow --target veri     --seed 44
    # بذرة 42 (تقييم فقط للموديلات الأصلية):
    python run_table6_seeds.py --source veri     --target cityflow --seed 42 --eval-only
    python run_table6_seeds.py --source cityflow --target veri     --seed 42 --eval-only
ثم:
    python aggregate_table6_seeds.py

⚠️ CityFlow لازم يكون نسخة التدريب (16,217 صورة، 490 هوية). السكربت يتأكد ويوقف إذا لا.
"""
import os, sys, json, math, time, random, argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

from config import CFG
from datasets import load_reid_dataset
import reid_model as _rm
from reid_model import ReIDModel
from losses import ReIDLoss
from train import (ReIDImageDataset, train_transform, build_optimizer,
                   build_scheduler, train_one_epoch, PKSampler)
from evaluate import average_query_expansion

# (الاسم, l_tri, l_cir, l_cdcl, use_sie) — نفس إعدادات run_retention.py
CONFIGS = [
    ('baseline', 0.0, 0.0, 0.0, False),
    ('Triplet',  1.5, 0.0, 0.0, False),
    ('Circle',   0.0, 0.5, 0.0, False),
    ('CDCL',     0.0, 0.0, 0.5, False),
    ('SIE',      0.0, 0.0, 0.0, True),
    ('MixStyle', 0.0, 0.0, 0.0, False),   # baseline + MixStyle [15] on patch tokens (R1-12 / R2-5)
]
DEFAULT_CONFIGS = 'baseline,Triplet,Circle,CDCL,SIE'


class TokenMixStyle(torch.nn.Module):
    """MixStyle (Zhou et al., ICLR 2021) for ViT tokens, training only.
    With probability p, the per-sample channel mean and std over the patch tokens are mixed
    with those of another sample in the batch: lam ~ Beta(alpha, alpha). The class token is untouched."""
    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__(); self.p, self.eps = p, eps
        self.beta = torch.distributions.Beta(alpha, alpha)
    def forward(self, x):                      # x: (B, 1+N, D)
        if not self.training or torch.rand(1).item() > self.p or x.size(0) < 2:   # torch RNG: restored by gradient checkpointing on recompute
            return x
        cls, t = x[:, :1], x[:, 1:]
        mu = t.mean(dim=1, keepdim=True); sig = (t.var(dim=1, keepdim=True) + self.eps).sqrt()
        mu, sig = mu.detach(), sig.detach()
        tn = (t - mu) / sig
        lam = self.beta.sample((x.size(0), 1, 1)).to(x.device, x.dtype)
        perm = torch.randperm(x.size(0), device=x.device)
        mu2, sig2 = mu * lam + mu[perm] * (1 - lam), sig * lam + sig[perm] * (1 - lam)
        return torch.cat([cls, tn * sig2 + mu2], dim=1)

MIXSTYLE_BLOCKS = (0, 1, 2)   # after the first three transformer blocks (early layers, as in the CNN version)


def attach_mixstyle(model):
    ms = TokenMixStyle()
    model.mixstyle = ms
    for b in MIXSTYLE_BLOCKS:
        model.vit.blocks[b].register_forward_hook(lambda mod, inp, out, ms=ms: ms(out) if model.training else out)
    return model
CAM_SCALE_TARGET = 0.0
EXPECTED_CITYFLOW = {'train_imgs': 16217, 'train_ids': 490, 'query': 613, 'gallery': 4264}
_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# كاميرات الهدف قد تتجاوز حجم embedding الكاميرا → نقصّ الرقم لمداه (أثره صفر لأن α_cam = 0)
_orig_sie = _rm.HierarchicalSIE.forward
def _safe_sie(self, feat, cam_ids, scene_ids=None, cam_scale=None):
    return _orig_sie(self, feat, cam_ids.clamp(0, self.E_cam.num_embeddings - 1),
                     scene_ids, cam_scale)
_rm.HierarchicalSIE.forward = _safe_sie


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


# ───────────── re-ranking بذاكرة قليلة (نفس خوارزمية evaluate.re_ranking، فرق ≤ 1.5e-7) ─────────────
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


def re_ranking(qf, gf):
    try:
        return re_ranking_lowmem(qf, gf, device='cuda' if torch.cuda.is_available() else 'cpu')
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print('      GPU ما كفى → CPU', flush=True)
        return re_ranking_lowmem(qf, gf, device='cpu')


# ───────────── تقييم ─────────────
def ap_per_query(dist, q_pids, q_cams, g_pids, g_cams):
    idx = np.argsort(dist, axis=1)
    ap = np.full(dist.shape[0], np.nan)
    for i in range(dist.shape[0]):
        order = idx[i]
        keep = ~((g_pids[order] == q_pids[i]) & (g_cams[order] == q_cams[i]))
        m = (g_pids[order] == q_pids[i])[keep]
        if m.any():
            ap[i] = ((m.cumsum() / (np.arange(len(m)) + 1.0)) * m).sum() / m.sum()
    return ap


@torch.no_grad()
def feats(model, items, size, scene_map, ignore_scene, cam_scale=None):
    et = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(_M, _S)])
    ld = DataLoader(ReIDImageDataset(items, et, scene_map=scene_map), batch_size=128,
                    num_workers=CFG.num_workers)
    model.eval()
    fs, ps, cs = [], [], []
    for imgs, pid, cam, dsid, scene in ld:
        imgs, c = imgs.to(CFG.device), cam.to(CFG.device)
        sc = None if ignore_scene else (scene.to(CFG.device) if scene.any() else None)
        f = model.extract(imgs, c, sc, cam_scale) + \
            model.extract(torch.flip(imgs, dims=[3]), c, sc, cam_scale)
        fs.append(F.normalize(f).cpu()); ps.append(pid); cs.append(cam)
    return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()


def ap_modes(model, data, size, scene_map, ignore_scene, cam_scale, modes):
    """يرجّع {mode: AP لكل query}. modes ضمن plain / aqe / rr / aqe_rr."""
    qf, qp, qc = feats(model, data['query'], size, scene_map, ignore_scene, cam_scale)
    gf, gp, gc = feats(model, data['gallery'], size, scene_map, ignore_scene, cam_scale)
    out = {}
    for m in modes:
        if m == 'plain':
            dist = torch.cdist(qf, gf, p=2).pow(2).numpy()
        elif m == 'aqe':
            q2, g2 = average_query_expansion(qf, gf)
            dist = torch.cdist(q2, g2, p=2).pow(2).numpy()
        elif m == 'rr':
            print(f'      re-ranking (N={qf.size(0) + gf.size(0)})...', flush=True)
            dist = re_ranking(qf, gf)
        elif m == 'aqe_rr':
            q2, g2 = average_query_expansion(qf, gf)
            print(f'      AQE + re-ranking (N={q2.size(0) + g2.size(0)})...', flush=True)
            dist = re_ranking(q2, g2)
        out[m] = ap_per_query(dist, qp, qc, gp, gc)
    return out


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
    s_in = float(bi.std(ddof=1))
    return {'delta_in': d_in, 'delta_in_sigma': s_in, 'delta_in_ci95': pct(bi),
            'delta_cross': d_x, 'delta_cross_sigma': float(bx.std(ddof=1)),
            'delta_cross_ci95': pct(bx),
            'R': (d_x / d_in) if abs(d_in) > 1e-9 else None, 'R_ci95': pct(br),
            'admitted_3sigma': bool(abs(d_in) >= 3 * s_in and abs(d_in) >= 0.1),
            'n_queries_in': int(vi.sum()), 'n_queries_cross': int(vx.sum())}


# ───────────── تدريب ─────────────
def train_one(name, l_tri, l_cir, l_cdcl, use_sie, src, src_scene, size,
              n_cls, n_cam, n_scenes, args, ckpt_path):
    print(f'\n{"=" * 60}\nتدريب: {name}  |  seed {args.seed}\n{"=" * 60}', flush=True)
    sie_cams = n_cam if use_sie else 1
    sie_scenes = n_scenes if use_sie else 0
    train_ds = ReIDImageDataset(src['train'], train_transform(size), scene_map=src_scene)
    set_seed(args.seed)                                   # كل تكوين يبدأ من نفس الحالة
    sampler = PKSampler(src['train'], P=CFG.batch_p, K=CFG.batch_k, seed=args.seed)
    loader = DataLoader(train_ds, batch_sampler=sampler,
                        num_workers=CFG.num_workers, pin_memory=True)
    model = ReIDModel(num_classes=n_cls, num_cameras=sie_cams, num_scenes=sie_scenes,
                      backbone=args.backbone, img_size=size, pretrained=True,
                      grad_checkpoint=CFG.grad_checkpoint,
                      feat_dropout=getattr(CFG, 'feat_dropout', 0.0)).to(CFG.device)
    if name == 'MixStyle':
        attach_mixstyle(model)
        print(f'  MixStyle on patch tokens after blocks {MIXSTYLE_BLOCKS} (p=0.5, alpha=0.1)')
    criterion = ReIDLoss(lambda_tri=l_tri, lambda_cir=l_cir, lambda_cdcl=l_cdcl).to(CFG.device)
    optimizer = build_optimizer(model, CFG)
    CFG.epochs = args.epochs
    CFG.restart_epoch = None
    scheduler = build_scheduler(optimizer, math.ceil(len(loader) / CFG.accum_steps), CFG)
    scaler = (torch.amp.GradScaler('cuda')
              if (CFG.device.type == 'cuda' and not CFG.use_bf16) else None)
    t0 = time.time()
    for epoch in range(args.epochs):
        train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, CFG, epoch)
    torch.save({'model': model.state_dict(), 'config': name,
                'source': args.source, 'target': args.target, 'seed': args.seed,
                'epochs': args.epochs, 'size': size, 'num_classes': n_cls,
                'num_cameras': sie_cams, 'num_scenes': sie_scenes,
                'backbone': args.backbone}, ckpt_path)
    print(f'  💾 {os.path.basename(ckpt_path)}  ({(time.time() - t0) / 3600:.1f} ساعة)', flush=True)
    del optimizer, scheduler
    return model


def load_ckpt(path):
    c = torch.load(path, map_location='cpu', weights_only=False)
    m = ReIDModel(num_classes=c['num_classes'], num_cameras=c['num_cameras'],
                  num_scenes=c['num_scenes'],
                  backbone=c.get('backbone', 'vit_base_patch16_224'),
                  img_size=tuple(c['size']), pretrained=False, grad_checkpoint=False)
    m.load_state_dict(c['model'])
    return m.to(CFG.device)


def check_cityflow(data, allow_other):
    got = {'train_imgs': len(data['train']),
           'train_ids': len({x[1] for x in data['train']}),
           'query': len(data['query']), 'gallery': len(data['gallery'])}
    print(f'CityFlow: {got}')
    if got != EXPECTED_CITYFLOW and not allow_other:
        sys.exit(f'❌ نسخة CityFlow غير نسخة التدريب. المتوقع {EXPECTED_CITYFLOW}. '
                 f'صحّح CFG.cityflow_root أو استخدم --allow-other-split')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, choices=['veri', 'cityflow'])
    ap.add_argument('--target', required=True, choices=['veri', 'cityflow'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--backbone', default='vit_base_patch16_224')
    ap.add_argument('--out', default=None, help='مجلد الإخراج (افتراضي CFG.output_dir/table6_seeds)')
    ap.add_argument('--eval-only', action='store_true', help='بدون تدريب: يقيّم الموديلات الموجودة فقط')
    ap.add_argument('--allow-other-split', action='store_true')
    ap.add_argument('--configs', default=DEFAULT_CONFIGS,
                    help='comma list; add MixStyle to train it, e.g. baseline,MixStyle')
    ap.add_argument('--veri-root', default=None, help='مجلد VeRi (افتراضي CFG.veri_root)')
    ap.add_argument('--cityflow-root', default=None,
                    help='مجلد CityFlow (افتراضي CFG.cityflow_root)')
    ap.add_argument('--legacy-dir', default=None,
                    help='مجلد موديلات جدول 6 الأصلية لبذرة 42 (افتراضي CFG.output_dir)')
    args = ap.parse_args()
    assert args.source != args.target

    out_dir = args.out or os.path.join(CFG.output_dir, 'table6_seeds')
    os.makedirs(out_dir, exist_ok=True)
    tag = f'{args.source}_to_{args.target}_seed{args.seed}'
    CFG.summary()
    print(f'🎲 seed = {args.seed}   |   {args.source} → {args.target}')
    size = (448, 224)        # نفس run_retention.py للمركبات

    def load_ds(name):
        root = ((args.cityflow_root or CFG.cityflow_root) if name == 'cityflow'
                else (args.veri_root or CFG.veri_root))
        if not os.path.isdir(root):
            sys.exit(f'❌ المجلد مو موجود: {root}  (حدده بـ --{name}-root)')
        print(f'{name}: {root}')
        if name == 'cityflow':
            d, sm = load_reid_dataset(name, root=root, return_scene_map=True)
            check_cityflow(d, args.allow_other_split)
            return d, sm
        d = load_reid_dataset(name, root=root)
        print(f'{name}: train {len(d["train"])}, query {len(d["query"])}, gallery {len(d["gallery"])}')
        if not d['train'] or not d['query'] or not d['gallery']:
            sys.exit(f'❌ {name} فارغ بالمسار {root}')
        return d, {}

    src, src_scene = load_ds(args.source)
    tgt, tgt_scene = load_ds(args.target)
    n_cls = max(x[1] for x in src['train']) + 1
    n_cam = max(x[2] for x in src['train']) + 1
    n_scenes = (max(src_scene.values()) + 1) if src_scene else 0
    print(f'{args.source}: {n_cls} صنف، {n_cam} خانة كاميرا، {n_scenes} خانة scene')

    aps = {}
    wanted = [c.strip() for c in args.configs.split(',')]
    if 'baseline' not in wanted: wanted = ['baseline'] + wanted
    for (name, l_tri, l_cir, l_cdcl, use_sie) in [c for c in CONFIGS if c[0] in wanted]:
        ckpt = os.path.join(out_dir, f'retention_{args.source}_to_{args.target}_{name}_seed{args.seed}.pt')
        legacy = os.path.join(args.legacy_dir or CFG.output_dir, f'retention_{args.source}_to_{args.target}_{name}.pt')
        if os.path.exists(ckpt):
            print(f'\n⏯ موجود: {os.path.basename(ckpt)}'); model = load_ckpt(ckpt)
        elif args.seed == 42 and os.path.exists(legacy):
            print(f'\n⏯ موديل جدول 6 الأصلي: {os.path.basename(legacy)}'); model = load_ckpt(legacy)
        elif args.eval_only:
            sys.exit(f'❌ --eval-only بس الموديل مو موجود: {ckpt}')
        else:
            model = train_one(name, l_tri, l_cir, l_cdcl, use_sie, src, src_scene, size,
                              n_cls, n_cam, n_scenes, args, ckpt)
        modes = ['plain', 'aqe', 'rr', 'aqe_rr'] if name == 'baseline' else ['plain']
        cached = [os.path.join(out_dir, f'ap_{tag}_{name if m == "plain" else name + "_" + m}_{side}.npy')
                  for m in modes for side in ('in', 'cross')]
        if all(os.path.exists(c) for c in cached):          # evaluated before a restart: reuse the saved AP arrays
            print(f'  ⏩ {name}: AP محفوظ مسبقاً، بدون إعادة تقييم', flush=True)
            for m in modes:
                key = name if m == 'plain' else f'{name}_{m}'
                aps[key] = (np.load(os.path.join(out_dir, f'ap_{tag}_{key}_in.npy')),
                            np.load(os.path.join(out_dir, f'ap_{tag}_{key}_cross.npy')))
                print(f'    {key:<16} mAP_in={np.nanmean(aps[key][0]) * 100:6.2f}   '
                      f'mAP_cross={np.nanmean(aps[key][1]) * 100:6.2f}', flush=True)
            del model; torch.cuda.empty_cache(); continue
        print(f'  تقييم {name}: المصدر...', flush=True)
        a_in = ap_modes(model, src, size, src_scene, False, None, modes)
        print(f'  تقييم {name}: الهدف (α_cam = 0)...', flush=True)
        a_x = ap_modes(model, tgt, size, tgt_scene, True, CAM_SCALE_TARGET, modes)
        for m in modes:
            key = name if m == 'plain' else f'{name}_{m}'
            aps[key] = (a_in[m], a_x[m])
            np.save(os.path.join(out_dir, f'ap_{tag}_{key}_in.npy'), a_in[m])
            np.save(os.path.join(out_dir, f'ap_{tag}_{key}_cross.npy'), a_x[m])
            print(f'    {key:<16} mAP_in={np.nanmean(a_in[m]) * 100:6.2f}   '
                  f'mAP_cross={np.nanmean(a_x[m]) * 100:6.2f}', flush=True)
        del model; torch.cuda.empty_cache()

    # bootstrap مزدوج لكل مكوّن مقابل baseline نفس البذرة
    rows = {}
    b_in, b_x = aps['baseline']
    for key in [k for k in ['Triplet', 'Circle', 'CDCL', 'SIE', 'MixStyle',
                'baseline_aqe', 'baseline_rr', 'baseline_aqe_rr'] if k in aps]:
        c_in, c_x = aps[key]
        rows[key] = paired_bootstrap(b_in, c_in, b_x, c_x)
        rows[key]['mAP_in'] = float(np.nanmean(c_in) * 100)
        rows[key]['mAP_cross'] = float(np.nanmean(c_x) * 100)
    result = {'source': args.source, 'target': args.target, 'seed': args.seed,
              'epochs': args.epochs, 'target_cam_scale': CAM_SCALE_TARGET, 'B': 1000,
              'baseline_mAP_in': float(np.nanmean(b_in) * 100),
              'baseline_mAP_cross': float(np.nanmean(b_x) * 100),
              'components': rows}
    path = os.path.join(out_dir, f'table6_{tag}.json')
    if os.path.exists(path):                       # keep rows from an earlier run of this seed
        old = json.load(open(path, encoding='utf-8'))
        for k, v in old.get('components', {}).items():
            result['components'].setdefault(k, v)
    json.dump(result, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    print(f'\n{"=" * 78}\n{args.source} → {args.target}   seed {args.seed}   '
          f'(baseline in {result["baseline_mAP_in"]:.2f}, cross {result["baseline_mAP_cross"]:.2f})')
    print(f'{"component":<16}{"Δin":>8}{"σ":>6}{"Δcross":>9}{"R":>8}   R 95% CI    3σ')
    for k, r in rows.items():
        R = f'{r["R"] * 100:.0f}%' if r['R'] is not None else '—'
        ci = f'[{r["R_ci95"][0] * 100:.0f}, {r["R_ci95"][1] * 100:.0f}]'
        print(f'{k:<16}{r["delta_in"]:>+8.2f}{r["delta_in_sigma"]:>6.2f}'
              f'{r["delta_cross"]:>+9.2f}{R:>8}   {ci:<12}{"yes" if r["admitted_3sigma"] else "no"}')
    print(f'\n✅ انحفظ: {path}')


if __name__ == '__main__':
    main()
