"""
bootstrap_retention.py — فواصل ثقة لـ Δ_in و Δ_cross و R بدون إعادة تدريب
==========================================================================
يستخدم الموديلات المحفوظة من run_retention.py:
    retention_{src}_to_{tgt}_{baseline|Triplet|Circle|CDCL|SIE|AQEpRR}[_seed{N}].pt
ويحسب AP لكل query، ثم paired bootstrap (B=1000) على queries المصدر والهدف.

المخرجات لكل مكوّن:
    Δ_in ± σ، فاصل ثقة 95% لـ Δ_in و Δ_cross و R، وهل |Δ_in| ≥ 3σ (شرط §3.8)

ملاحظة منهجية: run_retention يدرّب موديل مستقل لتكوين AQE+RR (نفس إعدادات
baseline). هنا نحسب أيضاً "AQE+RR (same weights)" = أوزان baseline نفسها
مع وبدون post-processing — هذا يعزل أثر المعالجة اللاحقة تماماً عن عشوائية التدريب.

التشغيل:
    python bootstrap_retention.py --source veri --target cityflow
    python bootstrap_retention.py --source cityflow --target veri
    python bootstrap_retention.py --source veri --target cityflow --seed 43   # لموديلات البذور
"""
import argparse
import json
import os

import numpy as np
import torch

from config import CFG
from datasets import load_reid_dataset
from reid_model import ReIDModel
from train import ReIDImageDataset
from evaluate import average_query_expansion, re_ranking
from eval_utils import ap_per_query, extract_feats, paired_bootstrap

NAMES = ['baseline', 'Triplet', 'Circle', 'CDCL', 'SIE', 'AQEpRR']


def load_model(path, device):
    c = torch.load(path, map_location='cpu', weights_only=False)
    m = ReIDModel(num_classes=c['num_classes'], num_cameras=c['num_cameras'],
                  num_scenes=c['num_scenes'], backbone=c['backbone'],
                  img_size=tuple(c['size']), pretrained=False, grad_checkpoint=False)
    m.load_state_dict(c['model'])
    return m.to(device).eval(), tuple(c['size'])


def ap_vector(model, data, size, scene_map, ignore_scene, use_rr, device):
    qf, qp, qc = extract_feats(model, data['query'], size, device, scene_map,
                               ignore_scene, CFG.num_workers, ReIDImageDataset)
    gf, gp, gc = extract_feats(model, data['gallery'], size, device, scene_map,
                               ignore_scene, CFG.num_workers, ReIDImageDataset)
    if use_rr:
        q2, g2 = average_query_expansion(qf, gf)
        n = q2.size(0) + g2.size(0)
        dev = 'cuda' if (device.type == 'cuda' and n <= 15000) else 'cpu'
        try:
            dist = re_ranking(q2, g2, k1=20, k2=6, lambda_value=0.3, device=dev)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            dist = re_ranking(q2, g2, k1=20, k2=6, lambda_value=0.3, device='cpu')
    else:
        dist = torch.cdist(qf, gf, p=2).pow(2).numpy()
    ap, _ = ap_per_query(dist, qp, qc, gp, gc)
    return ap


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--source', required=True)
    a.add_argument('--target', required=True)
    a.add_argument('--seed', type=int, default=None, help='لموديلات run_retention_seed')
    a.add_argument('--B', type=int, default=1000)
    args = a.parse_args()
    dev = CFG.device
    roots = {'veri': CFG.veri_root, 'cityflow': CFG.cityflow_root,
             'market': CFG.market_root,
             'msmt17': getattr(CFG, 'msmt17_root', r'C:/1paper/MSMT17_V1')}

    def load_ds(n):
        if n == 'cityflow':
            return load_reid_dataset(n, root=roots[n], return_scene_map=True)
        return load_reid_dataset(n, root=roots[n]), {}

    src, src_sc = load_ds(args.source)
    tgt, tgt_sc = load_ds(args.target)
    suffix = f'_seed{args.seed}' if args.seed is not None else ''

    aps = {}
    for name in NAMES:
        p = os.path.join(CFG.output_dir,
                         f'retention_{args.source}_to_{args.target}_{name}{suffix}.pt')
        print(f'\n▶ {name}: {os.path.basename(p)}')
        model, size = load_model(p, dev)
        rr = (name == 'AQEpRR')
        aps[name] = (ap_vector(model, src, size, src_sc, False, rr, dev),
                     ap_vector(model, tgt, size, tgt_sc, True, rr, dev))
        print(f'  in={np.nanmean(aps[name][0])*100:.2f}  cross={np.nanmean(aps[name][1])*100:.2f}')
        if name == 'baseline':
            # نفس أوزان baseline + AQE/RR → أثر post-processing الصافي
            aps['AQE+RR (same weights)'] = (
                ap_vector(model, src, size, src_sc, False, True, dev),
                ap_vector(model, tgt, size, tgt_sc, True, True, dev))
        del model
        torch.cuda.empty_cache()

    base_in, base_x = aps['baseline']
    out = {'source': args.source, 'target': args.target, 'seed': args.seed,
           'B': args.B, 'components': {}}
    print(f'\n{"Component":<24} {"Δ_in ± σ":>14} {"95% CI Δ_in":>18} '
          f'{"Δ_cross":>8} {"95% CI Δ_cross":>18} {"R":>6} {"95% CI R":>16} 3σ')
    for name in ['Triplet', 'Circle', 'CDCL', 'SIE', 'AQEpRR', 'AQE+RR (same weights)']:
        r = paired_bootstrap(base_in, aps[name][0], base_x, aps[name][1], B=args.B)
        out['components'][name] = r
        rr = f'{r["R"]*100:.0f}%' if r['R'] is not None else 'n/a'
        ci = lambda v: f'[{v[0]:+.2f}, {v[1]:+.2f}]'
        cir = f'[{r["R_ci95"][0]*100:.0f}, {r["R_ci95"][1]*100:.0f}]%'
        print(f'{name:<24} {r["delta_in"]:+6.2f} ± {r["delta_in_sigma"]:4.2f} {ci(r["delta_in_ci95"]):>18} '
              f'{r["delta_cross"]:+8.2f} {ci(r["delta_cross_ci95"]):>18} {rr:>6} {cir:>16} '
              f'{"✓" if r["admitted_3sigma"] else "✗"}')

    path = os.path.join(CFG.output_dir,
                        f'bootstrap_{args.source}_to_{args.target}{suffix}.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\n💾 {path}')


if __name__ == '__main__':
    main()
