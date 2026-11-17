"""
eval_market_official.py — إعادة تقييم Market-1501 بالبروتوكول الرسمي
====================================================================
المشكلة: datasets.load_market يُبقي صور الـ gallery ذات pid = -1 (junk).
البروتوكول الرسمي لـ Market-1501 يستبعدها من التقييم (junk_index)، ويُبقي
صور 0000 (distractors) كسلبيات. إبقاء الـ junk يخفض mAP و Rank-1، وقد يفسّر
Rank-1 = 79.3 الأقل من mAP = 82.2 بعد re-ranking.

يقيّم market_BEST.pt بأربع حالات: (junk مُبقى/مستبعد) × (plain / AQE+RR)،
مع نفس multi-scale TTA المستخدم بالنتيجة النهائية.

    python eval_market_official.py
    python eval_market_official.py --size 320 160      # لو الموديل النهائي دُرّب بـ 320×160
"""
import argparse, json, os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from config import CFG
from datasets import load_reid_dataset
from reid_model import ReIDModel
from train import ReIDImageDataset
from evaluate import evaluate

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default=os.path.join(CFG.output_dir, 'market_BEST.pt'))
ap.add_argument('--size', type=int, nargs=2, default=[256, 128])
a = ap.parse_args()

data = load_reid_dataset('market', root=CFG.market_root)
n_cls = max(x[1] for x in data['train']) + 1
n_cam = max(x[2] for x in data['train']) + 1
c = torch.load(a.ckpt, map_location='cpu', weights_only=False)
model = ReIDModel(num_classes=n_cls, num_cameras=n_cam, num_scenes=0,
                  backbone=c.get('backbone', 'vit_base_patch16_224'),
                  img_size=(256, 128), pretrained=False, grad_checkpoint=False)
model.load_state_dict(c['model']); model.to(CFG.device).eval()

size = tuple(a.size)
_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
et = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(_M, _S)])
r16 = lambda v: int(round(v / 16) * 16)
tta = [size, (r16(size[0] * .875), r16(size[1] * .875)), (r16(size[0] * 1.125), r16(size[1] * 1.125))]

out = {}
for name, gallery in [('junk_kept (as in paper)', data['gallery']),
                      ('official (junk pid=-1 removed)', [g for g in data['gallery'] if g[1] != -1])]:
    print(f'\n=== {name}: gallery={len(gallery)} ===')
    ql = DataLoader(ReIDImageDataset(data['query'], et), batch_size=128, num_workers=CFG.num_workers)
    gl = DataLoader(ReIDImageDataset(gallery, et), batch_size=128, num_workers=CFG.num_workers)
    r = evaluate(model, ql, gl, CFG.device, use_aqe=True, use_rerank=True, tta_sizes=tta,
                 rr_k1=25, rr_k2=9, rr_lambda=0.25)
    out[name] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in r.items()}
json.dump(out, open(os.path.join(CFG.output_dir, 'market_official_eval.json'), 'w'), indent=2)
print(json.dumps(out, indent=2))
