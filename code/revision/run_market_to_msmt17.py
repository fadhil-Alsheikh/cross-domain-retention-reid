"""
run_market_to_msmt17.py — جدول 7 بالبحث: Retention على Market-1501 → MSMT17
============================================================================
نفس بروتوكول §3.8 (جدول 6 للمركبات) لكن للأشخاص:
  • كل مكوّن يُقاس "معزولاً": baseline (CosFace فقط) + هذا المكوّن فقط
  • تدريب على Market-1501 فقط، 20 epoch، دقة 256×128 (نفس إعداد ablation الـ Market بالبحث)
  • Δ_in   = mAP على Market (query/gallery)          — مع − بدون
  • Δ_cross = mAP على MSMT17 (zero-shot، ما يتدرّب عليه أبداً) — مع − بدون
  • R = Δ_cross / Δ_in   (يُترك فارغ لو |Δ_in| < 0.1)

ليش ما نستخدم نتائج Market الموجودة بالبحث (جدول 4)؟
  جدول 4 تراكمي (كل مكوّن فوق اللي قبله)، والموديلات ما انحفظت، وما مقيّمة على MSMT17.
  جدول 7 يحتاج تكوينات معزولة + تقييم على MSMT17. لكن هذا السكربت يستخدم نفس إعداد
  جدول 4 بالضبط (256×128، 20 epoch)، فـ baseline لازم يطلع قريب من 74.85 (ID only بالبحث)
  — السكربت يطبع هذه المقارنة كفحص سلامة.

AQE+RR:
  • in-domain: يُحسب على نفس أوزان baseline (ما يحتاج تدريب إضافي)، RR قياسي (20/6/0.3)
  • cross: n/a — gallery الـ MSMT17 (82,161 صورة) أكبر من قدرة RR الكثيف (مصفوفة N×N)

يكمل من حيث توقف: كل تكوين يخلص يُحفظ بـ market_to_msmt17_partial.json،
ولو انقطع التشغيل وأعدته، يتخطى التكوينات المنتهية.

قبل التشغيل:
  1) نزّل MSMT17 (V1 أو V2) وضعه مثلاً بـ C:/1paper/MSMT17_V1
  2) أضف بـ config.py داخل قسم local:   self.msmt17_root = rf'{base}/MSMT17_V1'
  3) تأكد من القراءة:   python msmt17_loader.py C:/1paper/MSMT17_V1
     (المتوقع: query 11,659 / gallery 82,161 / 15 كاميرا)

التشغيل:
    python run_market_to_msmt17.py
    python run_market_to_msmt17.py --skip-rr      # لو RR على CPU بطيء جداً (يترك صف AQE+RR فارغ)

الوقت التقريبي على 4060: 5 تدريبات × ~36 دقيقة + تقييم MSMT17 (~10 دقائق لكل موديل)
                          + RR على Market (CPU) ≈ 4–5 ساعات.
"""
import argparse
import json
import math
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import CFG
from datasets import load_reid_dataset
from reid_model import ReIDModel
from losses import ReIDLoss
from train import (ReIDImageDataset, PKSampler, train_transform,
                   build_optimizer, build_scheduler, train_one_epoch)
from evaluate import average_query_expansion, re_ranking
from eval_utils import ap_per_query, eval_chunked
import reid_model as _rm
import msmt17_loader
import torch.nn.functional as F
import torchvision.transforms as T

msmt17_loader.register()

# ── حماية: embedding الكاميرا بحجم كاميرات Market (6، أو 1 بدون SIE)،
#    بينما MSMT17 فيه 15 كاميرا → index خارج المدى = CUDA error.
#    نقصّ رقم الكاميرا لمدى الـ embedding (للموديل فقط؛ التقييم يستخدم الكاميرا الحقيقية).
_orig_sie_fwd = _rm.HierarchicalSIE.forward
def _safe_sie_fwd(self, feat, cam_ids, scene_ids=None, cam_scale=None):
    cam_ids = cam_ids.clamp(0, self.E_cam.num_embeddings - 1)
    return _orig_sie_fwd(self, feat, cam_ids, scene_ids, cam_scale)
_rm.HierarchicalSIE.forward = _safe_sie_fwd

SIZE = (256, 128)          # نفس إعداد Market بجدول 4
EPOCHS = 20
SEED = 42
PAPER_MARKET_ID_ONLY = 74.85   # جدول 4: ID only (CosFace) على Market

# (الاسم, λ_tri, λ_cir, λ_cdcl, SIE)
CONFIGS = [
    ('baseline', 0.0, 0.0, 0.0, False),
    ('Triplet',  1.5, 0.0, 0.0, False),
    ('Circle',   0.0, 0.5, 0.0, False),
    ('CDCL',     0.0, 0.0, 0.5, False),
    ('SIE',      0.0, 0.0, 0.0, True),
]


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@torch.no_grad()
def extract_feats(model, items, cam_scale=None):
    """flip-TTA مثل run_retention. cam_scale=0.0 → يلغي embedding الكاميرا
    (كاميرات الهدف غير مرئية بالتدريب — نفس منطق §4.7.2 بالكود)."""
    et = T.Compose([T.Resize(SIZE, interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(_M, _S)])
    ld = DataLoader(ReIDImageDataset(items, et, scene_map={}),
                    batch_size=128, num_workers=CFG.num_workers)
    model.eval()
    fs, ps, cs = [], [], []
    for imgs, pid, cam, dsid, scene in ld:
        imgs, c = imgs.to(CFG.device), cam.to(CFG.device)
        f = model.extract(imgs, c, None, cam_scale) + \
            model.extract(torch.flip(imgs, dims=[3]), c, None, cam_scale)
        fs.append(F.normalize(f).cpu()); ps.append(pid); cs.append(cam)
    return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()


def evaluate_map(model, data, rr=False, cross=False):
    """mAP و R1 بنفس بروتوكول البحث (flip، استبعاد نفس pid+cam).
    gallery كبير → تقييم على دفعات بدون مصفوفة مسافات كاملة."""
    cs = 0.0 if cross else None
    qf, qp, qc = extract_feats(model, data['query'], cs)
    gf, gp, gc = extract_feats(model, data['gallery'], cs)
    if rr:
        q2, g2 = average_query_expansion(qf, gf)
        n = q2.size(0) + g2.size(0)
        dev = 'cuda' if (CFG.device.type == 'cuda' and n <= 15000) else 'cpu'
        print(f'    re-ranking على {dev} (N={n}) — على CPU قد ياخذ وقت...')
        try:
            dist = re_ranking(q2, g2, k1=20, k2=6, lambda_value=0.3, device=dev)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            dist = re_ranking(q2, g2, k1=20, k2=6, lambda_value=0.3, device='cpu')
        ap, h1 = ap_per_query(dist, qp, qc, gp, gc)
    elif qf.size(0) + gf.size(0) > 30000:
        ap, h1 = eval_chunked(qf, qp, qc, gf, gp, gc)
    else:
        dist = torch.cdist(qf, gf, p=2).pow(2).numpy()
        ap, h1 = ap_per_query(dist, qp, qc, gp, gc)
    return float(np.nanmean(ap) * 100), float(np.nanmean(h1) * 100)


def train_config(name, l_tri, l_cir, l_cdcl, use_sie, market, n_cls, n_cam):
    set_seed(SEED)
    items = market['train']
    loader = DataLoader(ReIDImageDataset(items, train_transform(SIZE)),
                        batch_sampler=PKSampler(items, P=CFG.batch_p, K=CFG.batch_k, seed=SEED),
                        num_workers=CFG.num_workers, pin_memory=True)
    model = ReIDModel(num_classes=n_cls, num_cameras=n_cam if use_sie else 1, num_scenes=0,
                      backbone='vit_base_patch16_224', img_size=SIZE, pretrained=True,
                      grad_checkpoint=CFG.grad_checkpoint,
                      feat_dropout=getattr(CFG, 'feat_dropout', 0.0)).to(CFG.device)
    crit = ReIDLoss(lambda_tri=l_tri, lambda_cir=l_cir, lambda_cdcl=l_cdcl).to(CFG.device)
    opt = build_optimizer(model, CFG)
    CFG.epochs = EPOCHS
    CFG.restart_epoch = None
    sched = build_scheduler(opt, math.ceil(len(loader) / CFG.accum_steps), CFG)
    scaler = (torch.amp.GradScaler('cuda')
              if (CFG.device.type == 'cuda' and not CFG.use_bf16) else None)
    for ep in range(EPOCHS):
        train_one_epoch(model, loader, crit, opt, sched, scaler, CFG, ep)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-rr', action='store_true',
                    help='يتخطى AQE+RR على Market (صف AQE+RR يبقى فارغ)')
    args = ap.parse_args()

    CFG.summary()
    msmt_root = getattr(CFG, 'msmt17_root', r'C:/1paper/MSMT17_V1')
    market = load_reid_dataset('market', root=CFG.market_root)
    msmt = load_reid_dataset('msmt17', root=msmt_root)
    n_cls = max(x[1] for x in market['train']) + 1
    n_cam = max(x[2] for x in market['train']) + 1
    print(f'Market: {len(market["train"])} صورة تدريب، {n_cls} هوية | '
          f'MSMT17 (هدف فقط): {len(msmt["query"])} query، {len(msmt["gallery"])} gallery')
    assert len(msmt['query']) > 0, f'MSMT17 غير موجود — تحقق من msmt17_root: {msmt_root}'

    part_path = os.path.join(CFG.output_dir, 'market_to_msmt17_partial.json')
    raw = json.load(open(part_path, encoding='utf-8')) if os.path.exists(part_path) else {}

    def save():
        json.dump(raw, open(part_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    for name, l_tri, l_cir, l_cdcl, use_sie in CONFIGS:
        if name in raw and (name != 'baseline' or 'AQE+RR' in raw or args.skip_rr):
            print(f'⏭  {name}: موجود مسبقاً (in={raw[name]["in"]:.2f}, cross={raw[name]["cross"]:.2f})')
            continue
        print(f'\n{"=" * 60}\n▶ {name}  (tri={l_tri}, cir={l_cir}, cdcl={l_cdcl}, SIE={use_sie})\n{"=" * 60}')
        model = train_config(name, l_tri, l_cir, l_cdcl, use_sie, market, n_cls, n_cam)
        m_in, r1_in = evaluate_map(model, market)
        m_x, r1_x = evaluate_map(model, msmt, cross=True)
        raw[name] = {'in': m_in, 'in_r1': r1_in, 'cross': m_x, 'cross_r1': r1_x}
        print(f'  ✅ {name}: Market mAP={m_in:.2f} R1={r1_in:.2f} | MSMT17 mAP={m_x:.2f} R1={r1_x:.2f}')
        if name == 'baseline':
            print(f'  🔎 فحص سلامة: ID only بجدول 4 = {PAPER_MARKET_ID_ONLY:.2f}، الآن = {m_in:.2f} '
                  f'(فرق {m_in - PAPER_MARKET_ID_ONLY:+.2f}؛ المتوقع ضمن ±1)')
            if not args.skip_rr:
                m_rr, r1_rr = evaluate_map(model, market, rr=True)
                raw['AQE+RR'] = {'in': m_rr, 'in_r1': r1_rr, 'cross': None, 'cross_r1': None}
                print(f'  ✅ AQE+RR (نفس أوزان baseline): Market mAP={m_rr:.2f} R1={r1_rr:.2f} | MSMT17: n/a')
        save()
        torch.save({'model': model.state_dict(), 'config': name, 'size': SIZE,
                    'num_classes': n_cls, 'num_cameras': n_cam if use_sie else 1, 'num_scenes': 0,
                    'backbone': 'vit_base_patch16_224', 'source': 'market', 'target': 'msmt17'},
                   os.path.join(CFG.output_dir, f'retention_market_to_msmt17_{name}.pt'))
        del model
        torch.cuda.empty_cache()

    # ── جدول 7 ──
    b_in, b_x = raw['baseline']['in'], raw['baseline']['cross']
    print(f'\n{"=" * 66}\nجدول 7 — Market-1501 → MSMT17   (baseline: in={b_in:.2f}, cross={b_x:.2f})\n{"=" * 66}')
    print(f'{"Component":<12}{"Δ_in":>9}{"Δ_cross":>10}{"R":>9}')
    table = {'source': 'market', 'target': 'msmt17', 'seed': SEED, 'size': list(SIZE), 'epochs': EPOCHS,
             'baseline_in': b_in, 'baseline_cross': b_x, 'components': {}}
    for name in ['Triplet', 'Circle', 'CDCL', 'SIE', 'AQE+RR']:
        if name not in raw:
            print(f'{name:<12}{"—":>9}{"n/a":>10}{"n/a":>9}')
            continue
        d_in = raw[name]['in'] - b_in
        d_x = None if raw[name]['cross'] is None else raw[name]['cross'] - b_x
        R = (d_x / d_in * 100) if (d_x is not None and abs(d_in) >= 0.1) else None
        print(f'{name:<12}{d_in:>+9.2f}' + (f'{d_x:>+10.2f}' if d_x is not None else f'{"n/a":>10}')
              + (f'{R:>8.0f}%' if R is not None else f'{"n/a":>9}'))
        table['components'][name] = {'delta_in': round(d_in, 2),
                                     'delta_cross': None if d_x is None else round(d_x, 2),
                                     'R': None if R is None else round(R, 1),
                                     'mAP_in': round(raw[name]['in'], 2),
                                     'mAP_cross': None if raw[name]['cross'] is None else round(raw[name]['cross'], 2)}
    out = os.path.join(CFG.output_dir, 'retention_market_to_msmt17.json')
    json.dump(table, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\n💾 {out}\n📤 أرسل هذا الملف (أو انسخ الجدول أعلاه) حتى نعبّي جدول 7 بالبحث.')


if __name__ == '__main__':
    main()
