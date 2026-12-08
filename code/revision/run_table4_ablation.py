"""run_table4_ablation.py - executable reconstruction of the cumulative in-domain ablation (Table 4).

The original run_ablation.py was not recovered. This script rebuilds its configurations from the console
logs kept in the repository (docs/table4_logs/): each row adds one component to the previous one.
    ID only (CosFace)  -> + Triplet (l_tri 1.5) -> + Circle (l_cir 0.5) -> + CDCL-fast (l_cdcl 0.5, vehicles only)
    -> + H-SIE (camera embedding, and scene embedding on CityFlow) -> + AQE + RR (test time, k1 25, k2 9, lambda 0.25)
Training: 20 epochs, seeded PK sampler (seed 42), the settings of config.py; 384x192 for vehicles, 256x128 for Market-1501.
Evaluation: flip, no multi-scale test augmentation; Market-1501 with the official protocol (junk pid -1 removed).
A rerun reproduces the configurations, not the exact numbers: GPU kernels are not bit-deterministic.

    python run_table4_ablation.py --dataset veri     --root D:\\1paper\\VeRi
    python run_table4_ablation.py --dataset cityflow --root D:\\1paper\\cityflow_reid_train490
    python run_table4_ablation.py --dataset market   --root D:\\1paper\\Market-1501\\Market-1501-v15.09.15
"""
import argparse, inspect, json, math, os, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from config import CFG
from datasets import load_reid_dataset
from reid_model import ReIDModel
from losses import ReIDLoss
from train import ReIDImageDataset, PKSampler, train_transform, build_optimizer, build_scheduler, train_one_epoch
from evaluate import compute_map_cmc, average_query_expansion, re_ranking

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True, choices=['veri', 'cityflow', 'market'])
ap.add_argument('--root', required=True)
ap.add_argument('--epochs', type=int, default=20)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--out', default='table4_' + 'run')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

VEHICLE = a.dataset in ('veri', 'cityflow')
SIZE = (384, 192) if VEHICLE else (256, 128)
# (row label, l_tri, l_cir, l_cdcl, H-SIE)
CHAIN = [('ID only (CosFace)', 0.0, 0.0, 0.0, False),
         ('+ Triplet', 1.5, 0.0, 0.0, False),
         ('+ Circle', 1.5, 0.5, 0.0, False)]
if VEHICLE:
    CHAIN.append(('+ CDCL-fast', 1.5, 0.5, 0.5, False))
CHAIN.append(('+ H-SIE', 1.5, 0.5, 0.5 if VEHICLE else 0.0, True))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


if a.dataset == 'cityflow':
    data, scene_map = load_reid_dataset('cityflow', root=a.root, return_scene_map=True)
else:
    data, scene_map = load_reid_dataset(a.dataset, root=a.root), {}
if a.dataset == 'market':
    data['gallery'] = [g for g in data['gallery'] if g[1] != -1]          # official protocol
n_cls = max(x[1] for x in data['train']) + 1
n_cam = max(x[2] for x in data['train']) + 1
n_scn = (max(scene_map.values()) + 1) if scene_map else 0
print(f'{a.dataset}: train {len(data["train"])}, {n_cls} ids, {n_cam} cameras, {n_scn} scenes | query {len(data["query"])} gallery {len(data["gallery"])}')

_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
et = T.Compose([T.Resize(SIZE, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(_M, _S)])


@torch.no_grad()
def extract(model, items):
    ld = DataLoader(ReIDImageDataset(items, et, scene_map=scene_map), batch_size=128, num_workers=CFG.num_workers)
    fs, ps, cs = [], [], []
    for imgs, pid, cam, dsid, scene in ld:
        imgs, cam = imgs.to(CFG.device), cam.to(CFG.device)
        sc = scene.to(CFG.device) if scene.any() else None
        f = model.extract(imgs, cam, sc) + model.extract(torch.flip(imgs, dims=[3]), cam, sc)
        fs.append(F.normalize(f).cpu()); ps.append(pid); cs.append(cam.cpu())
    return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()


def evaluate_model(model, post=False):
    model.eval()
    qf, qp, qc = extract(model, data['query']); gf, gp, gc = extract(model, data['gallery'])
    if post:
        q2, g2 = average_query_expansion(qf, gf)
        try:
            dist = re_ranking(q2, g2, k1=25, k2=9, lambda_value=0.25, device='cuda' if CFG.device.type == 'cuda' else 'cpu')
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); dist = re_ranking(q2, g2, k1=25, k2=9, lambda_value=0.25, device='cpu')
    else:
        dist = torch.cdist(qf, gf, p=2).pow(2).numpy()
    mAP, cmc = compute_map_cmc(dist, qp, qc, gp, gc)
    return round(float(mAP), 2), round(float(cmc[0]), 2)


res, model = {}, None
for label, l_tri, l_cir, l_cdcl, sie in CHAIN:
    print(f'\n=== {label}  (tri={l_tri}, cir={l_cir}, cdcl={l_cdcl}, H-SIE={sie}) ===', flush=True)
    set_seed(a.seed)
    loader = DataLoader(ReIDImageDataset(data['train'], train_transform(SIZE), scene_map=scene_map),
                        batch_sampler=PKSampler(data['train'], P=CFG.batch_p, K=CFG.batch_k, seed=a.seed),
                        num_workers=CFG.num_workers, pin_memory=True)
    kw = {'feat_dropout': getattr(CFG, 'feat_dropout', 0.0)} if 'feat_dropout' in inspect.signature(ReIDModel).parameters else {}
    model = ReIDModel(num_classes=n_cls, num_cameras=n_cam if sie else 1, num_scenes=n_scn if sie else 0,
                      img_size=SIZE, pretrained=True, grad_checkpoint=CFG.grad_checkpoint, **kw).to(CFG.device)
    crit = ReIDLoss(lambda_tri=l_tri, lambda_cir=l_cir, lambda_cdcl=l_cdcl).to(CFG.device)
    opt = build_optimizer(model, CFG); CFG.epochs = a.epochs; CFG.restart_epoch = None
    sch = build_scheduler(opt, math.ceil(len(loader) / CFG.accum_steps), CFG)
    scaler = torch.amp.GradScaler('cuda') if (CFG.device.type == 'cuda' and not CFG.use_bf16) else None
    for ep in range(a.epochs):
        train_one_epoch(model, loader, crit, opt, sch, scaler, CFG, ep)
    torch.save({'model': model.state_dict(), 'row': label, 'seed': a.seed, 'size': SIZE, 'num_classes': n_cls,
                'num_cameras': n_cam if sie else 1, 'num_scenes': n_scn if sie else 0},
               os.path.join(a.out, f'table4_{a.dataset}_{len(res)}.pt'))
    res[label] = evaluate_model(model)
    print(f'  {label}: mAP {res[label][0]}  R1 {res[label][1]}', flush=True)
    json.dump(res, open(os.path.join(a.out, f'table4_{a.dataset}.json'), 'w'), indent=2)
res['+ AQE + RR'] = evaluate_model(model, post=True)                    # test-time row on the last model
print(f'  + AQE + RR: mAP {res["+ AQE + RR"][0]}  R1 {res["+ AQE + RR"][1]}')
json.dump(res, open(os.path.join(a.out, f'table4_{a.dataset}.json'), 'w'), indent=2)
print('saved', os.path.join(a.out, f'table4_{a.dataset}.json'))
