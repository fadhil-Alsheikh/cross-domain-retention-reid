"""
run_4060.py — تشغيل ReID على الـ 4060 (أو أي جهاز محلي)
========================================================
كل التحسينات من نوتبوك Kaggle، بس للتشغيل المحلي.

الاستخدام:
    python run_4060.py --dataset cityflow
    python run_4060.py --dataset veri --epochs 60
    python run_4060.py --dataset market --backbone vit_large_patch16_224

المميزات:
  • يكتشف الـ 4060 تلقائياً (config.py)
  • scene-SIE لـ CityFlow
  • تقييم دوري + حفظ أفضل موديل
  • استئناف تلقائي لو توقف
  • تقييم نهائي كامل (RR + TTA) بعد التدريب

كل الأخطاء المحلولة من المحادثة مدمجة.
"""

import argparse
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

from config import CFG
from datasets import load_reid_dataset
from reid_model import ReIDModel
from losses import ReIDLoss
from train import (ReIDImageDataset, PKSampler, train_transform,
                   build_optimizer, build_scheduler, train_one_epoch)
from evaluate import evaluate


def standalone_eval(model, data, scene_map, size, device):
    """تقييم مستقل خام (بدون RR/TTA) للمراقبة الدورية."""
    model.eval()
    _M = (0.485, 0.456, 0.406); _S = (0.229, 0.224, 0.225)
    et = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(_M, _S)])

    def extract(items):
        ld = DataLoader(ReIDImageDataset(items, et, scene_map=scene_map),
                        batch_size=128, num_workers=CFG.num_workers)
        fs, ps, cs = [], [], []
        with torch.no_grad():
            for imgs, pid, cam, dsid, scene in ld:
                imgs = imgs.to(device); cam = cam.to(device); scene = scene.to(device)
                hs = scene.any()
                f = model.extract(imgs, cam, scene if hs else None)
                f2 = model.extract(torch.flip(imgs, dims=[3]), cam, scene if hs else None)
                f = F.normalize(f + f2)
                fs.append(f.cpu()); ps.append(pid); cs.append(cam.cpu())
        return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()

    qf, qp, qc = extract(data['query'])
    gf, gp, gc = extract(data['gallery'])
    dist = torch.cdist(qf, gf, p=2).pow(2).numpy()
    idx = np.argsort(dist, axis=1)
    matches = (gp[idx] == qp[:, None])
    aps, cmcs = [], []
    for i in range(len(qp)):
        rm = (gp[idx[i]] == qp[i]) & (gc[idx[i]] == qc[i])
        m = matches[i][~rm]
        if not m.any():
            continue
        c = m.cumsum(); c[c > 1] = 1; cmcs.append(c[0])
        nr = m.sum(); tmp = m.cumsum()
        pr = tmp / (np.arange(len(m)) + 1.0)
        aps.append((pr * m).sum() / nr)
    model.train()
    return np.mean(aps) * 100, np.mean(cmcs) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cityflow',
                    choices=['veri', 'cityflow', 'market'])
    ap.add_argument('--backbone', default='vit_base_patch16_224',
                    choices=['vit_base_patch16_224', 'vit_large_patch16_224'])
    ap.add_argument('--epochs', type=int, default=45)
    ap.add_argument('--eval-every', type=int, default=15)
    args = ap.parse_args()

    CFG.backbone = args.backbone
    CFG.epochs = args.epochs
    CFG.summary()

    DATASET = args.dataset
    # دقة أعلى للمركبات (448) — +1-3 mAP، أثقل على الذاكرة
    if DATASET in ('veri', 'cityflow'):
        size = (448, 224)
    else:
        size = (256, 128)
    root_map = {'veri': CFG.veri_root, 'cityflow': CFG.cityflow_root,
                'market': CFG.market_root}

    # ── الداتا (+ scene لـ cityflow) ──
    if DATASET == 'cityflow':
        data, scene_map = load_reid_dataset(DATASET, dsid=0,
                                            root=root_map[DATASET],
                                            return_scene_map=True)
        n_scenes = max(scene_map.values()) + 1 if scene_map else 0
    else:
        data = load_reid_dataset(DATASET, dsid=0, root=root_map[DATASET])
        scene_map, n_scenes = {}, 0

    train_items = data['train']
    assert train_items, f'لا توجد بيانات — تحقق من المسار: {root_map[DATASET]}'
    n_cls = max(x[1] for x in train_items) + 1
    n_cam = max(x[2] for x in train_items) + 1
    print(f'{DATASET}: {len(train_items)} صورة، {n_cls} صنف، '
          f'{n_cam} كام، {n_scenes} scene')

    train_ds = ReIDImageDataset(train_items, train_transform(size),
                                scene_map=scene_map)
    sampler = PKSampler(train_items, P=CFG.batch_p, K=CFG.batch_k, seed=42)
    loader = DataLoader(train_ds, batch_sampler=sampler,
                        num_workers=CFG.num_workers, pin_memory=True)

    model = ReIDModel(num_classes=n_cls, num_cameras=n_cam, num_scenes=n_scenes,
                      backbone=args.backbone, img_size=size, pretrained=True,
                      grad_checkpoint=CFG.grad_checkpoint,
                      feat_dropout=getattr(CFG, 'feat_dropout', 0.0)).to(CFG.device)
    print(f'معاملات: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.0f}M'
          + (f' | scene-SIE ({n_scenes})' if n_scenes > 0 else ''))

    criterion = ReIDLoss(lambda_tri=CFG.lambda_tri, lambda_cir=CFG.lambda_cir,
                         lambda_cdcl=CFG.lambda_cdcl).to(CFG.device)
    optimizer = build_optimizer(model, CFG)
    # ⚠️ steps_per_epoch = خطوات الـ optimizer الفعلية (بعد accumulation)
    steps_per_epoch = math.ceil(len(loader) / CFG.accum_steps)
    scheduler = build_scheduler(optimizer, steps_per_epoch, CFG)
    use_scaler = (CFG.device.type == 'cuda' and not CFG.use_bf16)
    scaler = torch.amp.GradScaler('cuda') if use_scaler else None

    # ── استئناف ──
    ckpt = os.path.join(CFG.output_dir, f'{DATASET}_last.pt')
    start_epoch = 0
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=CFG.device, weights_only=False)
        model.load_state_dict(c['model'])
        optimizer.load_state_dict(c['optimizer'])
        scheduler.load_state_dict(c['scheduler'])
        if scaler and c.get('scaler'):
            scaler.load_state_dict(c['scaler'])
        start_epoch = c['epoch'] + 1
        print(f'⏯ استئناف من epoch {start_epoch}')

    # ── حلقة التدريب ──
    best_map = 0
    best_path = os.path.join(CFG.output_dir, f'{DATASET}_BEST.pt')
    for epoch in range(start_epoch, args.epochs):
        train_one_epoch(model, loader, criterion, optimizer, scheduler,
                        scaler, CFG, epoch)
        # حفظ للاستئناف
        torch.save({'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'scaler': scaler.state_dict() if scaler else None,
                    'epoch': epoch}, ckpt)

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            mAP, r1 = standalone_eval(model, data, scene_map, size, CFG.device)
            print(f'  📊 [epoch {epoch+1}] mAP={mAP:.2f} R1={r1:.2f}')
            if mAP > best_map:
                best_map = mAP
                torch.save({'model': model.state_dict(), 'epoch': epoch,
                            'mAP': mAP}, best_path)
                print(f'  💾 أفضل موديل (mAP={mAP:.2f}) → {DATASET}_BEST.pt')

    print(f'\n✅ التدريب خلص. أفضل mAP={best_map:.2f}')

    # ── التقييم النهائي الكامل (RR + TTA) ──
    print('\n=== التقييم النهائي (RR + multi-scale TTA) ===')
    c = torch.load(best_path, map_location=CFG.device, weights_only=False)
    model.load_state_dict(c['model'])

    _M = (0.485, 0.456, 0.406); _S = (0.229, 0.224, 0.225)
    def etf(sz):
        return T.Compose([T.Resize(sz, interpolation=T.InterpolationMode.BICUBIC),
                          T.ToTensor(), T.Normalize(_M, _S)])
    ql = DataLoader(ReIDImageDataset(data['query'], etf(size), scene_map=scene_map),
                    batch_size=128, num_workers=CFG.num_workers)
    gl = DataLoader(ReIDImageDataset(data['gallery'], etf(size), scene_map=scene_map),
                    batch_size=128, num_workers=CFG.num_workers)

    def r16(v):
        return int(round(v / 16) * 16)
    h, w = size
    tta = [(h, w), (r16(h*0.875), r16(w*0.875)), (r16(h*1.125), r16(w*1.125))]
    print('أحجام TTA:', tta)

    results = evaluate(model, ql, gl, CFG.device, use_aqe=True,
                       use_rerank=True, tta_sizes=tta)
    print(f'\n🎯 {DATASET} النهائي:')
    print(results)


if __name__ == '__main__':
    main()
