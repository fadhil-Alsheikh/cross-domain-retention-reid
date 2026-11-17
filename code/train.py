"""
مرحلة 4 — حلقة التدريب
========================
تجمع: الموديل + الـ losses + الداتا، مع تحسينات الـ 4060.

المميزات:
  • gradient accumulation (batch فعّال 96 حتى على 8GB)
  • AMP بـ BF16 (على 4060) أو FP16 (على T4)
  • حفظ/استئناف — لو وقف التدريب يكمل من آخر checkpoint
  • warmup + cosine schedule
  • logging دوري

⚠️ فخ الـ accumulation: الـ hard-mining والـ BatchNorm يشوفون
   الدفعة الصغيرة (16) مو الفعّالة (96). نخفّفه بزيادة الهويات P.

التشغيل:
    from config import CFG
    python train.py    # يقرأ الإعدادات من config حسب البيئة
"""

import os
import sys
import time
import math
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms as T
from PIL import Image


# ══════════════════════════════════════════════════════════════
# Dataset + Sampler
# ══════════════════════════════════════════════════════════════
class ReIDImageDataset(Dataset):
    """يلفّ قائمة (path, pid, camid, dsid) + scene اختياري."""
    def __init__(self, items, transform, scene_map=None):
        self.items = items
        self.transform = transform
        self.scene_map = scene_map or {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, pid, cam, dsid = self.items[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        scene = self.scene_map.get(path, 0)
        return img, pid, cam, dsid, scene


class PKSampler(Sampler):
    """P هويات × K صور لكل دفعة."""
    def __init__(self, items, P, K, seed=None):
        self.P, self.K = P, K
        self.pid2idx = defaultdict(list)
        for i, (_, pid, _, _) in enumerate(items):
            self.pid2idx[pid].append(i)
        self.pids = list(self.pid2idx.keys())
        self.rng = random.Random(seed)
        self.num_batches = len(items) // (P * K)

    def __iter__(self):
        for _ in range(self.num_batches):
            pids = self.rng.sample(self.pids, min(self.P, len(self.pids)))
            batch = []
            for pid in pids:
                pool = self.pid2idx[pid]
                if len(pool) >= self.K:
                    batch += self.rng.sample(pool, self.K)
                else:
                    batch += self.rng.choices(pool, k=self.K)
            yield batch

    def __len__(self):
        return self.num_batches


# ══════════════════════════════════════════════════════════════
# Transforms (§4.1)
# ══════════════════════════════════════════════════════════════
_MEAN = (0.485, 0.456, 0.406)
_STD  = (0.229, 0.224, 0.225)

def train_transform(size):
    h, w = size
    return T.Compose([
        T.Resize((h, w), interpolation=T.InterpolationMode.BICUBIC),
        T.Pad(10),
        T.RandomCrop((h, w)),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(0.3, 0.3, 0.3, 0.05),   # +0.5-1 mAP (مثبت)
        T.ToTensor(),
        T.Normalize(_MEAN, _STD),
        T.RandomErasing(p=0.5),
    ])


# ══════════════════════════════════════════════════════════════
# Optimizer + Scheduler
# ══════════════════════════════════════════════════════════════
def build_optimizer(model, cfg):
    """backbone بـ lr صغير، الرأس بـ lr أكبر (§4.1)."""
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('vit.'):
            backbone_params.append(p)
        else:
            head_params.append(p)
    return torch.optim.AdamW([
        {'params': backbone_params, 'lr': cfg.lr_backbone},
        {'params': head_params,     'lr': cfg.lr_head},
    ], weight_decay=cfg.weight_decay)


def build_scheduler(optimizer, steps_per_epoch, cfg):
    """
    ⚠️ steps_per_epoch هنا لازم يكون عدد خطوات الـ OPTIMIZER الفعلية
    (بعد gradient accumulation)، مو عدد physical batches بالـ loader.

    scheduler.step() بـ train_one_epoch يُستدعى فقط مرة كل accum_steps
    (لما optimizer.step() فعلاً يصير). لو مرّرت len(loader) خام هنا
    (physical batches) بينما accum_steps > 1، الجدولة تُبنى على عدد
    خطوات أكبر بـ accum_steps من الحقيقي، فيصير:
      - الـ warmup ياخذ وقت أطول بكثير من warmup_epochs المطلوبة
        (فعلياً warmup_epochs × accum_steps من الـ epochs الحقيقية)
      - الموديل يمكن يقعد بمرحلة warmup (LR صاعد) طول التدريب
        كله بدل ما يدخل مرحلة cosine decay — وهذا يفسّر انحراف/تراجع
        الأداء بعد نقطة قمة مبكرة (مثال: mAP قمة epoch 30 ثم تراجع
        لاحقاً مع LR مستمر بالصعود).

    الاستخدام الصحيح (من الطرف المستدعي):
        steps_per_epoch = math.ceil(len(loader) / cfg.accum_steps)
        scheduler = build_scheduler(optimizer, steps_per_epoch, cfg)

    ⭐ إضافة: warm restart اختياري (SGDR-style) — لكسر جمود LR عند
    الاستئناف من checkpoint متقدّم وصل قريب من نهاية الجدولة (LR شبه صفر).
      - cfg.restart_epoch: الـ epoch (0-indexed) اللي تبدأ عندها دورة
        cosine ثانية. None = بدون restart (سلوك قديم، دورة واحدة).
      - cfg.restart_decay: ذروة الدورة الثانية كنسبة من الذروة الأصلية
        (مثلاً 0.4 = 40%). قفزة معتدلة تكسر الـ plateau بدون ما تخرب
        استقرار تركيبة الخسائر المتعددة (زي ما صار بتجربة
        CosineAnnealingWarmRestarts القديمة بقفزة كاملة).
    """
    total = cfg.epochs * steps_per_epoch
    warmup = cfg.warmup_epochs * steps_per_epoch
    restart_epoch = getattr(cfg, 'restart_epoch', None)
    restart_step  = restart_epoch * steps_per_epoch if restart_epoch is not None else None
    restart_decay = getattr(cfg, 'restart_decay', 0.4)
    min_lr_ratio  = 0.01     # لا ينزل تحت 1% (يتجنّب توقف التعلّم)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        if restart_step is not None and step >= restart_step:
            # ── الدورة الثانية (بعد الـ restart) ──
            cycle_total = max(total - restart_step, 1)
            prog = (step - restart_step) / cycle_total
            prog = min(prog, 1.0)
            cos = 0.5 * (1 + math.cos(math.pi * prog))
            return min_lr_ratio + (restart_decay - min_lr_ratio) * cos
        # ── الدورة الأولى (عادية، أو لو ماكو restart) ──
        cycle_end = restart_step if restart_step is not None else total
        prog = (step - warmup) / max(cycle_end - warmup, 1)
        prog = min(prog, 1.0)   # clamp إضافي (أمان لو steps تجاوزت total)
        cos = 0.5 * (1 + math.cos(math.pi * prog))
        return min_lr_ratio + (1 - min_lr_ratio) * cos
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ══════════════════════════════════════════════════════════════
# Checkpoint (حفظ/استئناف)
# ══════════════════════════════════════════════════════════════
def save_checkpoint(path, model, optimizer, scheduler, scaler,
                    epoch, best_map):
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict() if scaler else None,
        'epoch': epoch,
        'best_map': best_map,
    }, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None,
                    scaler=None, device='cpu'):
    ck = torch.load(path, map_location=device)
    model.load_state_dict(ck['model'])
    if optimizer and ck.get('optimizer'):
        optimizer.load_state_dict(ck['optimizer'])
    if scheduler and ck.get('scheduler'):
        scheduler.load_state_dict(ck['scheduler'])
    if scaler and ck.get('scaler'):
        scaler.load_state_dict(ck['scaler'])
    return ck.get('epoch', 0), ck.get('best_map', 0.0)


# ══════════════════════════════════════════════════════════════
# حلقة تدريب epoch واحد (مع gradient accumulation)
# ══════════════════════════════════════════════════════════════
def train_one_epoch(model, loader, criterion, optimizer, scheduler,
                    scaler, cfg, epoch):
    model.train()
    device = cfg.device
    accum = cfg.accum_steps
    running = defaultdict(float)
    t0 = time.time()

    optimizer.zero_grad(set_to_none=True)

    for step, (imgs, pids, cams, dsids, scenes) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        pids = pids.to(device, non_blocking=True)
        cams = cams.to(device, non_blocking=True)
        scenes = scenes.to(device, non_blocking=True)
        has_scene = scenes.any()

        with torch.autocast(device_type='cuda' if device.type == 'cuda'
                            else 'cpu', dtype=cfg.amp_dtype,
                            enabled=(device.type == 'cuda')):
            out = model(imgs, cams, labels=pids,
                        scene_ids=scenes if has_scene else None)
            # dsids للـ CDA (None في التدريب أحادي المصدر)
            ds = dsids.to(device) if dsids.unique().numel() > 1 else None
            loss, log = criterion(out, pids, cams, dsids=ds)
            loss = loss / accum

        if scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # خطوة optimizer كل accum دفعات
        if (step + 1) % accum == 0:
            stepped = True
            if scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                # نتحقق هل الـ scaler نفّذ الخطوة فعلاً (قد يتخطّاها لو inf/nan)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= scale_before
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            # scheduler يخطو فقط بعد خطوة optimizer ناجحة
            if stepped:
                scheduler.step()

        for k, v in log.items():
            running[k] += float(v.detach() if torch.is_tensor(v) else v)

        if (step + 1) % 50 == 0:
            avg = {k: v/(step+1) for k, v in running.items()}
            lr = optimizer.param_groups[0]['lr']
            msg = f'[ep{epoch} {step+1}/{len(loader)}] lr={lr:.1e} ' + \
                  ' '.join(f'{k}={avg[k]:.3f}' for k in
                           ('total','cls','tri','cir','cdcl') if k in avg)
            print(msg, flush=True)

    dt = (time.time() - t0) / 60
    print(f'Epoch {epoch} خلص | {dt:.1f} دقيقة | '
          f'total={running.get("total",0)/max(len(loader),1):.4f}')
    return dt


# ══════════════════════════════════════════════════════════════
# اختبار سريع (بدون تدريب فعلي — بس التحقق من التدفق)
# ══════════════════════════════════════════════════════════════
def _smoke_test():
    """يتأكد إن الحلقة تعمل على بيانات وهمية صغيرة، CPU."""
    from reid_model import ReIDModel
    from losses import ReIDLoss

    class FakeCfg:
        device = torch.device('cpu')
        accum_steps = 2
        amp_dtype = torch.float16
        lr_backbone = 4e-5; lr_head = 4e-4; weight_decay = 0.05
        epochs = 1; warmup_epochs = 0

    cfg = FakeCfg()

    # بيانات وهمية: 8 هويات × 4 = 32 صورة
    items = []
    tmpdir = '/tmp/smoke_imgs'
    os.makedirs(tmpdir, exist_ok=True)
    from PIL import Image as PILImage
    for pid in range(8):
        for k in range(4):
            p = f'{tmpdir}/{pid}_{k}.jpg'
            if not os.path.exists(p):
                PILImage.new('RGB', (192, 384),
                             (pid*30 % 255, k*60 % 255, 100)).save(p)
            items.append((p, pid, k % 2, 0))

    ds = ReIDImageDataset(items, train_transform((384, 192)))
    sampler = PKSampler(items, P=4, K=4, seed=0)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=0)

    model = ReIDModel(num_classes=8, num_cameras=2, num_scenes=0,
                      backbone='vit_base_patch16_224', img_size=(384, 192),
                      pretrained=False, grad_checkpoint=False)
    criterion = ReIDLoss()
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = math.ceil(len(loader) / cfg.accum_steps)
    scheduler = build_scheduler(optimizer, steps_per_epoch, cfg)

    print('smoke test — حلقة تدريب على بيانات وهمية (CPU)...')
    dt = train_one_epoch(model, loader, criterion, optimizer, scheduler,
                         None, cfg, epoch=0)

    # اختبار الحفظ/الاستئناف
    ckpt = '/tmp/smoke_ckpt.pt'
    save_checkpoint(ckpt, model, optimizer, scheduler, None, 0, 0.0)
    ep, bm = load_checkpoint(ckpt, model, optimizer, scheduler, None)
    print(f'checkpoint حُفظ واستُؤنف: epoch={ep}, best_map={bm}')
    print('✓ حلقة التدريب تعمل')


if __name__ == '__main__':
    _smoke_test()
