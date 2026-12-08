"""eval_market_ckpt.py - same computation as eval_market_official.py, for any Market-1501 checkpoint.
    python eval_market_ckpt.py --root <Market-1501 root> --ckpt market_BEST.pt --out out.json [--no-rr]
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
ap.add_argument('--root', required=True)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--no-rr', action='store_true')
ap.add_argument('--size', type=int, nargs=2, default=[256, 128])
a = ap.parse_args()

data = load_reid_dataset('market', root=a.root)
n_cls = max(x[1] for x in data['train']) + 1
n_cam = max(x[2] for x in data['train']) + 1
c = torch.load(a.ckpt, map_location='cpu', weights_only=False)
print('checkpoint:', a.ckpt, '| epoch:', c.get('epoch'), flush=True)
model = ReIDModel(num_classes=n_cls, num_cameras=n_cam, num_scenes=0,
                  backbone=c.get('backbone', 'vit_base_patch16_224'),
                  img_size=(256, 128), pretrained=False, grad_checkpoint=False)
model.load_state_dict(c['model']); model.to(CFG.device).eval()

size = tuple(a.size)
_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
et = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(_M, _S)])
r16 = lambda v: int(round(v / 16) * 16)
tta = [size, (r16(size[0] * .875), r16(size[1] * .875)), (r16(size[0] * 1.125), r16(size[1] * 1.125))]

out = {'checkpoint': os.path.basename(a.ckpt), 'epoch': c.get('epoch')}
for name, gallery in [('junk_kept', data['gallery']),
                      ('official', [g for g in data['gallery'] if g[1] != -1])]:
    print(f'\n=== {name}: gallery={len(gallery)} ===', flush=True)
    ql = DataLoader(ReIDImageDataset(data['query'], et), batch_size=128, num_workers=CFG.num_workers)
    gl = DataLoader(ReIDImageDataset(gallery, et), batch_size=128, num_workers=CFG.num_workers)
    r = evaluate(model, ql, gl, CFG.device, use_aqe=not a.no_rr, use_rerank=not a.no_rr, tta_sizes=tta,
                 rr_k1=25, rr_k2=9, rr_lambda=0.25)
    out[name] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in r.items()}
json.dump(out, open(a.out, 'w'), indent=2)
print(json.dumps(out, indent=2))
