"""
train_cda_ablation.py (= train_cda_sweep.py + paths, CityFlow check, AP arrays, norm diagnostics)
Revision 2: R1-4 (Lnorm ablation, feature-norm monitoring, identity separation) and R2-3 (term isolation).
Runs used in the paper (all from this script, balanced sampling, ImageNet weights, 30 epochs, 384x192):
    python train_cda_ablation.py --tag cda_full   ROOTS
    python train_cda_ablation.py --tag nocda      ROOTS --no-cda
    python train_cda_ablation.py --tag cda_noCam  ROOTS --gamma-cam 0
    python train_cda_ablation.py --tag cda_noDS   ROOTS --gamma-ds 0
    python train_cda_ablation.py --tag cda_noNorm ROOTS --gamma-norm 0
  ROOTS = --veri-root D:\1paper\VeRi --cityflow-root D:\1paper\cityflow_reid_train490 --out D:\2paper\checkpoints\cda_ablation
Then: python summarize_cda.py --dir D:\2paper\checkpoints\cda_ablation
---- original header ----
train_cda_sweep.py — تجارب حساسية CDA (ملاحظة المقيّم 5)
=========================================================
نسخة من train_cda.py مع معاملات قابلة للتغيير من سطر الأوامر، حتى نفصل
أثر CDA عن: طريقة أخذ العينات، وزن الخسارة، وكل مكوّن من مكوّناتها الثلاثة.

الفروق عن train_cda.py:
  • --lambda-cda / --gamma-cam / --gamma-ds / --gamma-norm
  • --no-cda           : نفس الإعداد بالضبط بدون CDA (λ_cda = 0) — المرجع
  • --sampling proportional : نسبة VeRi/CityFlow بالدفعة حسب حجم كل داتاسيت
                              بدل 50/50 (يفصل أثر oversampling CityFlow)
  • --pretrained (افتراضي) : ⚠️ train_cda.py الأصلي فيه pretrained=False
                              — تأكد أي إعداد أنتج أرقام جدول 5
  • --seed، --tag، وتقييم نهائي plain + AQE/RR بنفس إعدادات الـ ablation
  • يحفظ joint_{tag}.json بالنتائج

خطة التشغيل المقترحة (كل تشغيل ≈ 10 ساعات على 4060):
  الأولوية 1 (تكفي للرد على المقيّم):
    python train_cda_sweep.py --tag nocda_bal      --no-cda
    python train_cda_sweep.py --tag cda_bal        (الافتراضي = الورقة)
    python train_cda_sweep.py --tag cda_noDS       --gamma-ds 0
    python train_cda_sweep.py --tag cda_lam03      --lambda-cda 0.3
  الأولوية 2:
    python train_cda_sweep.py --tag nocda_prop     --no-cda --sampling proportional
    python train_cda_sweep.py --tag cda_prop       --sampling proportional
    python train_cda_sweep.py --tag cda_noCam      --gamma-cam 0
    python train_cda_sweep.py --tag cda_lam01      --lambda-cda 0.1
  بعدها:  python summarize_cda.py

---- الوصف الأصلي ----
train_cda.py — تدريب مشترك (Joint) بـ CDA loss على VeRi + CityFlow
=====================================================================
جدول 7 من الورقة: يدرّب موديل واحد على الداتاسيتين معاً بـ CDALoss
(L_CDA = γ1·L_cam + γ2·L_dataset + γ3·L_norm) عشان يحسّن قابلية النقل
عبر الداتاسيتات (cross-dataset transferability).

⚠️ هذا سيناريو "VeRi↔CityFlow" بس من أصل 4 بالورقة — السيناريوهين
   الباقيين (Market→MSMT17, Market→Occluded-Duke) يحتاجون داتاسيتات
   مو موجودة عندك بعد.

الاستخدام:
    python train_cda.py --epochs 30
    python train_cda.py --epochs 30 --high-res   # 448×224 بدل 384×192
"""
import os
import json
import math
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict
from torch.utils.data import DataLoader, Sampler
from torchvision import transforms as T

from config import CFG
from datasets import load_reid_dataset
from reid_model import ReIDModel
from losses import ReIDLoss
from train import (
    ReIDImageDataset, train_transform, build_optimizer, build_scheduler,
    train_one_epoch,
)
from evaluate import evaluate


# ══════════════════════════════════════════════════════════════
# Sampler مشترك — يضمن كل دفعة فيها هويات من الاثنين (CDA يشتغل
# كل خطوة، مو بالصدفة كما لو استخدمنا PKSampler عادي على قائمة مدموجة)
# ══════════════════════════════════════════════════════════════
class JointPKSampler(Sampler):
    """P/2 هويات من داتاسيت A + P/2 من B، K صور لكل هوية."""
    def __init__(self, items, P, K, seed=None, mode='balanced'):
        assert P % 2 == 0, 'P لازم يكون زوجي (يتقسم نص/نص بين الداتاسيتين)'
        self.P, self.K = P, K
        self.pid2idx_a, self.pid2idx_b = defaultdict(list), defaultdict(list)
        for i, (_, pid, _, dsid) in enumerate(items):
            (self.pid2idx_a if dsid == 0 else self.pid2idx_b)[pid].append(i)
        self.pids_a = list(self.pid2idx_a.keys())
        self.pids_b = list(self.pid2idx_b.keys())
        self.rng = __import__('random').Random(seed)
        # ⭐ FIX: عدد الدفعات مبني على إجمالي عدد الصور (زي PKSampler
        # الأصلي بـtrain.py) — مو على عدد الهويات. الطريقة القديمة كانت
        # تحدد num_batches بـ min(pids_a, pids_b)//(P/2)، وبما إن CityFlow
        # أصناف أقل من VeRi، صار كل epoch يغطي ~7% بس من البيانات
        # (245 دفعة بدل ~3446 المتوقعة لنفس حجم البيانات المدموجة).
        n_total_images = len(items)
        self.num_batches = n_total_images // (P * K)
        # balanced: P/2 + P/2 (إعداد الورقة)
        # proportional: حسب عدد صور كل داتاسيت (VeRi أكبر بـ ~2.3×)
        n_a = sum(len(v) for v in self.pid2idx_a.values())
        n_b = sum(len(v) for v in self.pid2idx_b.values())
        if mode == 'proportional':
            self.p_a = max(1, min(P - 1, round(P * n_a / (n_a + n_b))))
        else:
            self.p_a = P // 2
        self.p_b = P - self.p_a
        print(f'JointPKSampler[{mode}]: {self.p_a} هوية VeRi + {self.p_b} هوية CityFlow لكل دفعة')

    def _sample_half(self, pid2idx, pids, half_p):
        chosen = self.rng.sample(pids, min(half_p, len(pids)))
        batch = []
        for pid in chosen:
            pool = pid2idx[pid]
            if len(pool) >= self.K:
                batch += self.rng.sample(pool, self.K)
            else:
                batch += self.rng.choices(pool, k=self.K)
        return batch

    def __iter__(self):
        for _ in range(self.num_batches):
            batch = (self._sample_half(self.pid2idx_a, self.pids_a, self.p_a) +
                     self._sample_half(self.pid2idx_b, self.pids_b, self.p_b))
            self.rng.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches


def _offset_items(items, pid_off, cam_off):
    return [(p, pid + pid_off, cam + cam_off, dsid) for (p, pid, cam, dsid) in items]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--eval-every', type=int, default=10)
    ap.add_argument('--backbone', default='vit_base_patch16_224')
    ap.add_argument('--high-res', action='store_true',
                    help='448×224 بدل 384×192 (أثقل على الذاكرة/الوقت)')
    ap.add_argument('--tag', required=True, help='اسم التجربة → joint_{tag}.pt/json')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-cda', action='store_true', help='λ_cda = 0 (المرجع)')
    ap.add_argument('--lambda-cda', type=float, default=1.0)
    ap.add_argument('--gamma-cam', type=float, default=0.1)
    ap.add_argument('--gamma-ds', type=float, default=0.1)
    ap.add_argument('--gamma-norm', type=float, default=0.05)
    ap.add_argument('--sampling', choices=['balanced', 'proportional'], default='balanced')
    ap.add_argument('--veri-root', default=None)
    ap.add_argument('--cityflow-root', default=None)
    ap.add_argument('--out', default=None, help='output folder (default CFG.output_dir)')
    ap.add_argument('--allow-other-split', action='store_true')
    ap.add_argument('--scratch', action='store_true',
                    help='بدون أوزان ImageNet (سلوك train_cda.py الأصلي)')
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    if args.veri_root: CFG.veri_root = args.veri_root
    if args.cityflow_root: CFG.cityflow_root = args.cityflow_root
    if args.out: CFG.output_dir = args.out
    os.makedirs(CFG.output_dir, exist_ok=True)
    lam_cda = 0.0 if args.no_cda else args.lambda_cda

    size = (448, 224) if args.high_res else (384, 192)
    CFG.epochs = args.epochs
    CFG.summary()

    # ── تحميل الداتاسيتين (dsid: veri=0, cityflow=1 — افتراضي بالكود) ──
    veri = load_reid_dataset('veri', dsid=0, root=CFG.veri_root)
    cf, scene_map_cf = load_reid_dataset('cityflow', dsid=1,
                                         root=CFG.cityflow_root,
                                         return_scene_map=True)
    _got = (len(cf['train']), len({x[1] for x in cf['train']}), len(cf['query']), len(cf['gallery']))
    print(f'VeRi train {len(veri["train"])} | CityFlow train/ids/query/gallery {_got}')
    if _got != (16217, 490, 613, 4264) and not args.allow_other_split:
        raise SystemExit('CityFlow is not the 490-identity training copy; use --cityflow-root or --allow-other-split')
    assert veri['train'] and veri['query'] and veri['gallery'], 'VeRi empty: check --veri-root'
    # ⚠️ SIE-scene معطّلة بهالتجربة (مساحتين scene من داتاسيتين مختلفين
    # يصعب توحيدهم بدون تعقيد إضافي) — نحتفظ بس بـ camera-SIE
    n_cls_veri = max(x[1] for x in veri['train']) + 1
    n_cam_veri = max(x[2] for x in veri['train']) + 1
    n_cls_cf = max(x[1] for x in cf['train']) + 1
    n_cam_cf = max(x[2] for x in cf['train']) + 1

    # نوحّد مساحة الـ IDs والكاميرات: cityflow يُزاح فوق veri
    cf_train_off = _offset_items(cf['train'], n_cls_veri, n_cam_veri)
    cf_query_off = _offset_items(cf['query'], 0, n_cam_veri)      # pid ما يحتاج يتوحّد للتقييم داخل نفس الداتاسيت
    cf_gallery_off = _offset_items(cf['gallery'], 0, n_cam_veri)

    n_cls_total = n_cls_veri + n_cls_cf
    n_cam_total = n_cam_veri + n_cam_cf
    print(f'VeRi: {n_cls_veri} صنف، {n_cam_veri} كام | '
          f'CityFlow: {n_cls_cf} صنف، {n_cam_cf} كام')
    print(f'الموحّد: {n_cls_total} صنف، {n_cam_total} كام')

    merged_train = veri['train'] + cf_train_off

    train_ds = ReIDImageDataset(merged_train, train_transform(size))
    sampler = JointPKSampler(merged_train, P=CFG.batch_p, K=CFG.batch_k, seed=args.seed,
                             mode=args.sampling)
    loader = DataLoader(train_ds, batch_sampler=sampler,
                        num_workers=CFG.num_workers, pin_memory=True)
    print(f'دفعات لكل epoch: {len(sampler)} (P={CFG.batch_p}/2 لكل داتاسيت × K={CFG.batch_k})')

    model = ReIDModel(num_classes=n_cls_total, num_cameras=n_cam_total, num_scenes=0,
                      backbone=args.backbone, img_size=size, pretrained=not args.scratch,
                      grad_checkpoint=CFG.grad_checkpoint,
                      feat_dropout=getattr(CFG, 'feat_dropout', 0.0)).to(CFG.device)
    print(f'معاملات: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.0f}M')

    # ⭐ γ1=γ2=0.1, γ3=0.05 (معادلة 7 بالورقة)
    criterion = ReIDLoss(lambda_tri=CFG.lambda_tri, lambda_cir=CFG.lambda_cir,
                         lambda_cdcl=CFG.lambda_cdcl, lambda_cda=lam_cda,
                         cda_cfg={'gamma_cam': args.gamma_cam,
                                  'gamma_dataset': args.gamma_ds,
                                  'gamma_norm': args.gamma_norm}).to(CFG.device)
    print(f'CDA: λ={lam_cda} γ_cam={args.gamma_cam} γ_ds={args.gamma_ds} '
          f'γ_norm={args.gamma_norm} | sampling={args.sampling} | '
          f'pretrained={not args.scratch} | seed={args.seed}')
    optimizer = build_optimizer(model, CFG)
    steps_per_epoch = math.ceil(len(loader) / CFG.accum_steps)
    CFG.restart_epoch = None  # تجربة جديدة، بدون استئناف warm-restart
    scheduler = build_scheduler(optimizer, steps_per_epoch, CFG)
    use_scaler = (CFG.device.type == 'cuda' and not CFG.use_bf16)
    scaler = torch.amp.GradScaler('cuda') if use_scaler else None

    ckpt = os.path.join(CFG.output_dir, f'joint_{args.tag}.pt')
    start_epoch = 0
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=CFG.device, weights_only=False)
        model.load_state_dict(c['model']); optimizer.load_state_dict(c['optimizer'])
        scheduler.load_state_dict(c['scheduler'])
        if scaler and c.get('scaler'):
            scaler.load_state_dict(c['scaler'])
        start_epoch = c['epoch'] + 1
        print(f'⏯ استئناف من epoch {start_epoch}')
    else:
        print('▶ بدء جديد (تدريب مشترك CDA)')

    def _ap_per_query(dist, qp, qc, gp, gc):
        idx = np.argsort(dist, axis=1); ap = np.full(dist.shape[0], np.nan)
        for i in range(dist.shape[0]):
            o = idx[i]; keep = ~((gp[o] == qp[i]) & (gc[o] == qc[i])); m = (gp[o] == qp[i])[keep]
            if m.any(): ap[i] = ((m.cumsum() / (np.arange(len(m)) + 1.0)) * m).sum() / m.sum()
        return ap

    @torch.no_grad()
    def norm_diagnostics(items, size_):
        """R1-4: pre-BN feature norms and identity separation on a test split."""
        _M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        et = T.Compose([T.Resize(size_, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(_M, _S)])
        model.eval(); fs, ps = [], []
        for imgs, pid, cam, dsid, scene in DataLoader(ReIDImageDataset(items, et), batch_size=128, num_workers=CFG.num_workers):
            fs.append(model.forward_features(imgs.to(CFG.device), cam.to(CFG.device), None).float().cpu()); ps.append(pid)
        model.train()
        f = torch.cat(fs); p = torch.cat(ps).numpy(); n = f.norm(dim=1).numpy()
        ids = np.unique(p); id_mean = np.array([n[p == i].mean() for i in ids])
        fn = F.normalize(f, dim=1).numpy()
        cent = np.stack([fn[p == i].mean(0) for i in ids]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
        intra = np.mean([np.linalg.norm(fn[p == i] - cent[k], axis=1).mean() for k, i in enumerate(ids)])
        cd = np.linalg.norm(cent[:, None] - cent[None], axis=2); inter = cd[np.triu_indices(len(ids), 1)].mean()
        return {'norm_mean': float(n.mean()), 'norm_std': float(n.std()),
                'id_norm_cv': float(id_mean.std() / id_mean.mean()),
                'intra_dist': float(intra), 'inter_centroid_dist': float(inter),
                'separation_ratio': float(inter / intra), 'n_images': int(len(n)), 'n_ids': int(len(ids))}

    def eval_domain(items_query, items_gallery, size_, use_rr=False, return_ap=False):
        """يستخدم compute_map_cmc المثبتة من evaluate.py (نفس اللي أعطت
        أرقام سليمة على Market/VeRi/CityFlow) — بدل حساب CMC يدوي كان
        يعطي أرقام R1 شاذة (أوطأ من mAP، مستحيل عملياً)."""
        from evaluate import compute_map_cmc
        _M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        et = T.Compose([T.Resize(size_, interpolation=T.InterpolationMode.BICUBIC),
                        T.ToTensor(), T.Normalize(_M, _S)])
        model.eval()
        def extract(items):
            ld = DataLoader(ReIDImageDataset(items, et), batch_size=128,
                            num_workers=CFG.num_workers)
            fs, ps, cs = [], [], []
            with torch.no_grad():
                for imgs, pid, cam, dsid, scene in ld:
                    imgs, cam = imgs.to(CFG.device), cam.to(CFG.device)
                    f = model.extract(imgs, cam, None)
                    f2 = model.extract(torch.flip(imgs, dims=[3]), cam, None)
                    f = F.normalize(f + f2)
                    fs.append(f.cpu()); ps.append(pid); cs.append(cam.cpu())
            return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()
        qf, qp, qc = extract(items_query); gf, gp, gc = extract(items_gallery)
        if use_rr:
            # نفس إعدادات جدول 4 (ablation): AQE ثم RR (25/9/0.25)
            from evaluate import average_query_expansion, re_ranking
            q2, g2 = average_query_expansion(qf, gf)
            try:
                dist = re_ranking(q2, g2, k1=25, k2=9, lambda_value=0.25,
                                  device='cuda' if CFG.device.type == 'cuda' else 'cpu')
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                dist = re_ranking(q2, g2, k1=25, k2=9, lambda_value=0.25, device='cpu')
        else:
            dist = torch.cdist(qf, gf, p=2).pow(2).numpy()
        mAP, cmc = compute_map_cmc(dist, qp, qc, gp, gc)
        model.train()
        if return_ap:
            return float(mAP), float(cmc[0]), _ap_per_query(dist, qp, qc, gp, gc)
        return float(mAP), float(cmc[0])

    for epoch in range(start_epoch, args.epochs):
        train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, CFG, epoch)
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'scaler': scaler.state_dict() if scaler else None,
                    'epoch': epoch, 'n_cls_veri': n_cls_veri, 'n_cam_veri': n_cam_veri,
                    'n_cls_total': n_cls_total, 'n_cam_total': n_cam_total}, ckpt)

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            mAP_v, r1_v = eval_domain(veri['query'], veri['gallery'], size)
            mAP_c, r1_c = eval_domain(cf_query_off, cf_gallery_off, size)
            print(f'  📊 [epoch {epoch+1}] VeRi(joint): mAP={mAP_v:.2f} R1={r1_v:.2f} | '
                  f'CityFlow(joint): mAP={mAP_c:.2f} R1={r1_c:.2f}')

    # ── تقييم نهائي: plain + AQE/RR لكل domain ──
    res = {'tag': args.tag, 'seed': args.seed, 'lambda_cda': lam_cda,
           'gamma_cam': args.gamma_cam, 'gamma_ds': args.gamma_ds,
           'gamma_norm': args.gamma_norm, 'sampling': args.sampling,
           'pretrained': not args.scratch, 'epochs': args.epochs,
           'size': list(size)}
    for dom, q, g in [('veri', veri['query'], veri['gallery']),
                      ('cityflow', cf_query_off, cf_gallery_off)]:
        for rr in (False, True):
            m, r1, ap = eval_domain(q, g, size, use_rr=rr, return_ap=True)
            np.save(os.path.join(CFG.output_dir, f'ap_joint_{args.tag}_{dom}_{"rr" if rr else "plain"}.npy'), ap)
            res[f'{dom}_{"rr" if rr else "plain"}'] = {'mAP': round(m, 2), 'r1': round(r1, 2)}
            print(f'  {dom} {"AQE+RR" if rr else "plain"}: mAP={m:.2f} R1={r1:.2f}')
    for dom, q, g in [('veri', veri['query'], veri['gallery']), ('cityflow', cf_query_off, cf_gallery_off)]:
        res[f'{dom}_diagnostics'] = norm_diagnostics(q + g, size)
        print(f'  {dom} diagnostics: {res[f"{dom}_diagnostics"]}')
    out = os.path.join(CFG.output_dir, f'joint_{args.tag}.json')
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\n✅ خلص. 💾 {out}')


if __name__ == '__main__':
    main()
