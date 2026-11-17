"""
run_retention_seed.py — نفس run_retention.py لكن مع بذرة قابلة للتحديد (--seed)
=================================================================================
الفرق الوحيد عن الأصل:
  • --seed يضبط random / numpy / torch / cuDNN + بذرة PKSampler
  • اسم ملف الإخراج يحمل البذرة: retention_{src}_to_{tgt}_seed{N}.json
  • يدعم msmt17 كهدف (يحتاج msmt17_loader.py + CFG.msmt17_root)
  • نفس إعدادات الورقة: 20 epoch، 448×224 للمركبات، RR قياسي (20/6/0.3)

التشغيل (3 بذور لكل اتجاه):
    python run_retention_seed.py --source veri --target cityflow --seed 42
    python run_retention_seed.py --source veri --target cityflow --seed 43
    python run_retention_seed.py --source veri --target cityflow --seed 44
    (ونفسها لـ cityflow→veri و market→msmt17)
ثم:  python aggregate_seeds.py

---- الوصف الأصلي ----
run_retention.py — جدول 7 (Retention): Δ_in و Δ_cross لكل مكوّن معزول
========================================================================
حسب تعريف الورقة (معادلات 8-10، فقرة 82): كل مكوّن يُقاس "معزولاً"
(isolated) — يُضاف للـ baseline لحاله ويُزال منه، مو تراكمياً.

لكل مكوّن X:
    Δ_in    = mAP(source→source, baseline+X) − mAP(source→source, baseline)
    Δ_cross = mAP(source→target, baseline+X) − mAP(source→target, baseline)   [zero-shot]
    R = Δ_cross / Δ_in

المكوّنات المعزولة (كل واحد = baseline + هذا المكوّن فقط):
    baseline  = ID only (CosFace)
    +Triplet  = baseline + triplet
    +Circle   = baseline + circle
    +CDCL     = baseline + cdcl
    +SIE      = baseline + SIE
    +AQE+RR   = baseline + post-processing (وقت التقييم فقط، نفس أوزان baseline)

الاستخدام:
    python run_retention.py --source veri --target cityflow --epochs 20
    python run_retention.py --source cityflow --target veri --epochs 20

يحفظ: retention_{source}_to_{target}.json
"""
import os
import json
import math
import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

from config import CFG
from datasets import load_reid_dataset
from reid_model import ReIDModel
from losses import ReIDLoss
from train import (
    ReIDImageDataset, train_transform, build_optimizer, build_scheduler,
    train_one_epoch, PKSampler,
)
from evaluate import evaluate, compute_map_cmc
try:
    import msmt17_loader          # يسجّل 'msmt17' في load_reid_dataset
    msmt17_loader.register()
except ImportError:
    pass


def set_seed(seed):
    """يثبّت كل مصادر العشوائية — مطلوب لتكرار التجربة (ملاحظة المقيّم 2)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


# ── المكوّنات المعزولة: كل واحد = baseline + هذا المكوّن فقط ──
# (الاسم, l_tri, l_cir, l_cdcl, use_sie, use_postproc)
ISOLATED_CONFIGS = [
    ("baseline",  0.0, 0.0, 0.0, False, False),   # ID only (CosFace)
    ("Triplet",   1.5, 0.0, 0.0, False, False),   # baseline + triplet
    ("Circle",    0.0, 0.5, 0.0, False, False),   # baseline + circle فقط
    ("CDCL",      0.0, 0.0, 0.5, False, False),   # baseline + cdcl فقط
    ("SIE",       0.0, 0.0, 0.0, True,  False),   # baseline + SIE فقط
    ("AQE+RR",    0.0, 0.0, 0.0, False, True),    # baseline + post-processing
]


def _mean_ap(model, q_items, g_items, size, scene_map, device, use_rr=False,
             ignore_scene=False):
    """يستخرج features ويحسب mAP (مع RR اختياري).

    ignore_scene: لو True، يتجاهل scene تماماً — يُستخدم بالتقييم cross-domain
    لأن الهدف قد ما يكون عنده scenes (VeRi) أو scenes مختلفة عن المصدر."""
    _M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    et = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(_M, _S)])
    model.eval()

    def extract(items):
        ld = DataLoader(ReIDImageDataset(items, et, scene_map=scene_map),
                        batch_size=128, num_workers=CFG.num_workers)
        fs, ps, cs = [], [], []
        with torch.no_grad():
            for imgs, pid, cam, dsid, scene in ld:
                imgs, cam = imgs.to(device), cam.to(device)
                sc = None if ignore_scene else (scene.to(device) if scene.any() else None)
                f = model.extract(imgs, cam, sc)
                f2 = model.extract(torch.flip(imgs, dims=[3]), cam, sc)
                f = F.normalize(f + f2)
                fs.append(f.cpu()); ps.append(pid); cs.append(cam.cpu())
        return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()

    qf, qp, qc = extract(q_items)
    gf, gp, gc = extract(g_items)

    # gallery ضخم (MSMT17: ~94k صورة) — مصفوفة N×N ما تنحمل بالذاكرة
    if qf.size(0) + gf.size(0) > 30000:
        from eval_utils import eval_chunked
        model.train()
        if use_rr:
            print('  ⚠️ re-ranking غير ممكن على هذا الحجم (N×N) — AQE+RR يُسجَّل n/a')
            return float('nan')
        ap, _ = eval_chunked(qf, qp, qc, gf, gp, gc)
        return float(np.nanmean(ap) * 100)

    if use_rr:
        from evaluate import average_query_expansion, re_ranking
        qf2, gf2 = average_query_expansion(qf, gf)
        n = qf2.size(0) + gf2.size(0)
        dev = 'cuda' if (device.type == 'cuda' and n <= 15000) else 'cpu'
        try:
            dist = re_ranking(qf2, gf2, k1=20, k2=6, lambda_value=0.3, device=dev)
        except torch.cuda.OutOfMemoryError:
            import gc; gc.collect(); torch.cuda.empty_cache()
            dist = re_ranking(qf2, gf2, k1=20, k2=6, lambda_value=0.3, device='cpu')
    else:
        dist = torch.cdist(qf, gf, p=2).pow(2).numpy()

    mAP, cmc = compute_map_cmc(dist, qp, qc, gp, gc)
    model.train()
    return float(mAP)


def train_isolated(name, l_tri, l_cir, l_cdcl, use_sie, use_pp,
                   src_data, src_scene, tgt_data, tgt_scene,
                   size, n_cls, n_cam, n_scenes, args):
    """يدرّب موديل بمكوّن معزول، يرجّع (mAP_in, mAP_cross)."""
    print(f'\n{"="*55}\nمكوّن معزول: {name}\n{"="*55}')

    sie_cams = n_cam if use_sie else 1
    sie_scenes = n_scenes if use_sie else 0

    train_ds = ReIDImageDataset(src_data['train'], train_transform(size),
                                scene_map=src_scene)
    set_seed(args.seed)   # كل تكوين يبدأ من نفس الحالة العشوائية
    sampler = PKSampler(src_data['train'], P=CFG.batch_p, K=CFG.batch_k, seed=args.seed)
    loader = DataLoader(train_ds, batch_sampler=sampler,
                        num_workers=CFG.num_workers, pin_memory=True)

    model = ReIDModel(num_classes=n_cls, num_cameras=sie_cams, num_scenes=sie_scenes,
                      backbone=args.backbone, img_size=size, pretrained=True,
                      grad_checkpoint=CFG.grad_checkpoint,
                      feat_dropout=getattr(CFG, 'feat_dropout', 0.0)).to(CFG.device)
    criterion = ReIDLoss(lambda_tri=l_tri, lambda_cir=l_cir,
                         lambda_cdcl=l_cdcl).to(CFG.device)
    optimizer = build_optimizer(model, CFG)
    steps_per_epoch = math.ceil(len(loader) / CFG.accum_steps)
    CFG.epochs = args.epochs
    CFG.restart_epoch = None
    scheduler = build_scheduler(optimizer, steps_per_epoch, CFG)
    use_scaler = (CFG.device.type == 'cuda' and not CFG.use_bf16)
    scaler = torch.amp.GradScaler('cuda') if use_scaler else None

    for epoch in range(args.epochs):
        train_one_epoch(model, loader, criterion, optimizer, scheduler,
                        scaler, CFG, epoch)

    # ── in-domain mAP (source→source) ──
    mAP_in = _mean_ap(model, src_data['query'], src_data['gallery'],
                      size, src_scene, CFG.device, use_rr=use_pp)
    # ── cross-domain mAP (source→target، zero-shot) ──
    # ignore_scene=True: الهدف قد ما عنده scenes (VeRi) أو مختلفة عن المصدر
    mAP_cross = _mean_ap(model, tgt_data['query'], tgt_data['gallery'],
                         size, tgt_scene, CFG.device, use_rr=use_pp,
                         ignore_scene=True)

    print(f'  {name}: in-domain={mAP_in:.2f}  cross={mAP_cross:.2f}')

    # ⭐ حفظ الموديل المعزول (كل تكوين) — للاستخدام المستقبلي بدون إعادة تدريب
    safe_name = name.replace('+', 'p').replace(' ', '_')
    save_path = os.path.join(
        CFG.output_dir,
        f'retention_{args.source}_to_{args.target}_{safe_name}_seed{args.seed}.pt')
    torch.save({'model': model.state_dict(),
                'config': name,
                'mAP_in': mAP_in, 'mAP_cross': mAP_cross,
                'source': args.source, 'target': args.target, 'seed': args.seed,
                'size': size, 'num_classes': n_cls,
                'num_cameras': sie_cams, 'num_scenes': sie_scenes,
                'backbone': args.backbone}, save_path)
    print(f'  💾 حُفظ الموديل → {os.path.basename(save_path)}')

    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    return mAP_in, mAP_cross


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, choices=['veri', 'cityflow', 'market'])
    ap.add_argument('--target', required=True, choices=['veri', 'cityflow', 'market', 'msmt17'])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--backbone', default='vit_base_patch16_224')
    args = ap.parse_args()
    assert args.source != args.target

    CFG.summary()
    set_seed(args.seed)
    print(f'🎲 seed = {args.seed}')
    size = (448, 224) if args.source in ('veri', 'cityflow') else (256, 128)
    root_map = {'veri': CFG.veri_root, 'cityflow': CFG.cityflow_root,
                'market': CFG.market_root,
                'msmt17': getattr(CFG, 'msmt17_root', r'C:/1paper/MSMT17_V1')}

    def load_ds(name):
        if name == 'cityflow':
            d, sm = load_reid_dataset(name, root=root_map[name], return_scene_map=True)
            return d, sm
        return load_reid_dataset(name, root=root_map[name]), {}

    src_data, src_scene = load_ds(args.source)
    tgt_data, tgt_scene = load_ds(args.target)

    n_cls = max(x[1] for x in src_data['train']) + 1
    n_cam = max(x[2] for x in src_data['train']) + 1
    n_scenes = (max(src_scene.values()) + 1) if src_scene else 0
    print(f'{args.source}: {n_cls} صنف، {n_cam} كام، {n_scenes} scene')
    print(f'الهدف {args.target}: {len(tgt_data["query"])} query, {len(tgt_data["gallery"])} gallery')

    # ── نشغّل كل مكوّن معزول ──
    raw = {}
    for (name, l_tri, l_cir, l_cdcl, use_sie, use_pp) in ISOLATED_CONFIGS:
        mAP_in, mAP_cross = train_isolated(
            name, l_tri, l_cir, l_cdcl, use_sie, use_pp,
            src_data, src_scene, tgt_data, tgt_scene,
            size, n_cls, n_cam, n_scenes, args)
        raw[name] = {'in': mAP_in, 'cross': mAP_cross}

    # ── نحسب Δ_in، Δ_cross، R لكل مكوّن (مقابل baseline) ──
    base_in = raw['baseline']['in']
    base_cross = raw['baseline']['cross']

    print(f'\n{"="*70}')
    print(f'جدول 7 — Retention: {args.source} → {args.target}')
    print(f'{"="*70}')
    print(f'{"Component":<12} {"Δ_in":>8} {"Δ_cross":>9} {"R":>8}')
    print(f'{"-"*70}')
    print(f'{"baseline":<12} {base_in:>8.2f} {base_cross:>9.2f}  (مرجع)')

    table = {'source': args.source, 'target': args.target, 'seed': args.seed,
             'baseline_in': base_in, 'baseline_cross': base_cross,
             'components': {}}
    for name in ['Triplet', 'Circle', 'CDCL', 'SIE', 'AQE+RR']:
        d_in = raw[name]['in'] - base_in
        d_cross = raw[name]['cross'] - base_cross
        # R حسب safeguards الورقة (فقرة 86)
        if abs(d_in) < 0.1:
            R = None  # undefined (زي CDA)
            R_str = '—(Δin≈0)'
        elif d_in < 0:
            R = d_cross / d_in
            R_str = f'{R*100:.0f}%(Δin<0)'
        else:
            R = d_cross / d_in
            R_str = f'{R*100:.0f}%'
        print(f'{name:<12} {d_in:>+8.2f} {d_cross:>+9.2f} {R_str:>8}')
        table['components'][name] = {
            'delta_in': round(d_in, 2), 'delta_cross': round(d_cross, 2),
            'R': round(R*100, 1) if R is not None else None,
            'mAP_in': round(raw[name]['in'], 2),
            'mAP_cross': round(raw[name]['cross'], 2),
        }

    out = f'{CFG.output_dir}/retention_{args.source}_to_{args.target}_seed{args.seed}.json'
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(table, f, ensure_ascii=False, indent=2)
    print(f'\n💾 حُفظ: {out}')


if __name__ == '__main__':
    main()
