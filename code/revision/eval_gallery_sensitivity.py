"""
eval_gallery_sensitivity.py - R2-4: sensitivity of test-time post-processing to gallery size and distractors.
Evaluation only, Table 6 baseline weights (seed 42). No training.

Run from the paper code folder (D:\\1paper\\code), next to run_table6_seeds.py:
    python eval_gallery_sensitivity.py --veri-root D:\\1paper\\VeRi --cityflow-root D:\\1paper\\cityflow_reid_v3 ^
        --legacy-dir D:\\2paper\\checkpoints --out D:\\2paper\\checkpoints\\gallery_sensitivity

CityFlow -> VeRi : VeRi gallery + 0 / 2,500 / 5,000 / 10,000 distractors drawn from VeRi image_train
                   (relabelled with negative ids so they never match a query).
VeRi -> CityFlow : CityFlow gallery subsampled to 25 / 50 / 75 / 100 % of every identity's images (>=1 kept).
Both use the retention baseline weights and alpha_cam = 0 on the target. Output: gallery_sensitivity.json
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import run_table6_seeds as R6          # safe-SIE patch, feats, re_ranking_lowmem, ap_per_query, load_ckpt
from config import CFG
from datasets import load_reid_dataset
from evaluate import average_query_expansion

SIZE = (448, 224)
RR = (20, 6, 0.3)
DISTRACTORS = [0, 2500, 5000, 10000]
FRACTIONS = [0.25, 0.5, 0.75, 1.0]
DRAW_SEED = 0
T0 = time.time()
hrs = lambda: (time.time() - T0) / 3600


def mAP(dist, qp, qc, gp, gc):
    ap = R6.ap_per_query(dist, qp, qc, gp, gc)
    return float(np.nanmean(ap) * 100)


def four_modes(qf, qp, qc, gf, gp, gc, tag=''):
    out = {}
    out['plain'] = mAP(torch.cdist(qf, gf).pow(2).numpy(), qp, qc, gp, gc)
    q2, g2 = average_query_expansion(qf, gf)
    out['aqe'] = mAP(torch.cdist(q2, g2).pow(2).numpy(), qp, qc, gp, gc)
    for m, (a, b) in [('rr', (qf, gf)), ('aqe_rr', (q2, g2))]:
        print(f'      {tag} {m} (N={a.size(0) + b.size(0)})...', flush=True)
        try:
            dist = R6.re_ranking_lowmem(a, b, *RR, device='cuda')
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); dist = R6.re_ranking_lowmem(a, b, *RR, device='cpu')
        out[m] = mAP(dist, qp, qc, gp, gc)
    return out


def retention(src, tgt):
    r = {}
    for m in ['aqe', 'rr', 'aqe_rr']:
        din, dx = src[m] - src['plain'], tgt[m] - tgt['plain']
        r[m] = {'delta_in': din, 'delta_cross': dx, 'R': (dx / din) if abs(din) > 1e-9 else None}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--veri-root', required=True)
    ap.add_argument('--cityflow-root', required=True)
    ap.add_argument('--legacy-dir', required=True, help='folder with retention_*_baseline.pt (seed 42)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, 'gallery_sensitivity.json')

    veri = load_reid_dataset('veri', root=a.veri_root)
    cf, cf_scene = load_reid_dataset('cityflow', root=a.cityflow_root, return_scene_map=True)
    print(f"VeRi q/g/train {len(veri['query'])}/{len(veri['gallery'])}/{len(veri['train'])} | "
          f"CityFlow q/g {len(cf['query'])}/{len(cf['gallery'])}", flush=True)

    M_C2V = os.path.join(a.legacy_dir, 'retention_cityflow_to_veri_baseline.pt')
    M_V2C = os.path.join(a.legacy_dir, 'retention_veri_to_cityflow_baseline.pt')
    for p in (M_C2V, M_V2C):
        if not os.path.exists(p): sys.exit(f'missing baseline checkpoint: {p}')

    res = json.load(open(out_path, encoding='utf-8')) if os.path.exists(out_path) else {'rr_params': RR, 'draw_seed': DRAW_SEED}

    # ---------- CityFlow -> VeRi : distractors from VeRi train ----------
    if 'cityflow_to_veri' not in res:
        print(f'\n[{hrs():.2f} h] CityFlow -> VeRi (distractors)', flush=True)
        model = R6.load_ckpt(M_C2V)
        s_qf, s_qp, s_qc = R6.feats(model, cf['query'], SIZE, cf_scene, False, None)
        s_gf, s_gp, s_gc = R6.feats(model, cf['gallery'], SIZE, cf_scene, False, None)
        src = four_modes(s_qf, s_qp, s_qc, s_gf, s_gp, s_gc, 'src')
        print('  source (CityFlow):', {k: round(v, 2) for k, v in src.items()}, flush=True)
        t_qf, t_qp, t_qc = R6.feats(model, veri['query'], SIZE, {}, True, 0.0)
        t_gf, t_gp, t_gc = R6.feats(model, veri['gallery'], SIZE, {}, True, 0.0)
        rng = np.random.default_rng(DRAW_SEED)
        pool = list(veri['train']); order = rng.permutation(len(pool))[:max(DISTRACTORS)]
        dpool = [(pool[i][0], -1000 - k, pool[i][2], pool[i][3]) for k, i in enumerate(order)]
        d_gf, _, d_gc = R6.feats(model, dpool, SIZE, {}, True, 0.0)
        d_gp = np.array([-1000 - k for k in range(len(dpool))])
        res['cityflow_to_veri'] = {'source': src, 'levels': {}}
        for n in DISTRACTORS:
            gf = torch.cat([t_gf, d_gf[:n]]); gp = np.concatenate([t_gp, d_gp[:n]]); gc = np.concatenate([t_gc, d_gc[:n]])
            tgt = four_modes(t_qf, t_qp, t_qc, gf, gp, gc, f'+{n}')
            res['cityflow_to_veri']['levels'][str(n)] = {'gallery_size': int(len(gp)), 'target': tgt, 'retention': retention(src, tgt)}
            print(f'  +{n} (gallery {len(gp)}): plain {tgt["plain"]:.2f} rr {tgt["rr"]:.2f}  R_rr={res["cityflow_to_veri"]["levels"][str(n)]["retention"]["rr"]["R"]:.2f}', flush=True)
            json.dump(res, open(out_path, 'w'), indent=2)
        del model; torch.cuda.empty_cache()

    # ---------- VeRi -> CityFlow : gallery subsampling ----------
    if 'veri_to_cityflow' not in res:
        print(f'\n[{hrs():.2f} h] VeRi -> CityFlow (subsampling)', flush=True)
        model = R6.load_ckpt(M_V2C)
        s_qf, s_qp, s_qc = R6.feats(model, veri['query'], SIZE, {}, False, None)
        s_gf, s_gp, s_gc = R6.feats(model, veri['gallery'], SIZE, {}, False, None)
        src = four_modes(s_qf, s_qp, s_qc, s_gf, s_gp, s_gc, 'src')
        print('  source (VeRi):', {k: round(v, 2) for k, v in src.items()}, flush=True)
        t_qf, t_qp, t_qc = R6.feats(model, cf['query'], SIZE, cf_scene, True, 0.0)
        t_gf, t_gp, t_gc = R6.feats(model, cf['gallery'], SIZE, cf_scene, True, 0.0)
        by_id = {}
        for k, p in enumerate(t_gp): by_id.setdefault(int(p), []).append(k)
        res['veri_to_cityflow'] = {'source': src, 'levels': {}}
        for f in FRACTIONS:
            rng = np.random.default_rng(DRAW_SEED); keep = []
            for p, ks in by_id.items():
                ks = list(ks); rng.shuffle(ks); keep += ks[:max(1, round(f * len(ks)))]
            keep = np.array(sorted(keep))
            tgt = four_modes(t_qf, t_qp, t_qc, t_gf[keep], t_gp[keep], t_gc[keep], f'{int(f*100)}%')
            res['veri_to_cityflow']['levels'][str(f)] = {'gallery_size': int(len(keep)), 'target': tgt, 'retention': retention(src, tgt)}
            print(f'  {int(f*100)}% (gallery {len(keep)}): plain {tgt["plain"]:.2f} rr {tgt["rr"]:.2f}  R_rr={res["veri_to_cityflow"]["levels"][str(f)]["retention"]["rr"]["R"]:.2f}', flush=True)
            json.dump(res, open(out_path, 'w'), indent=2)
        del model; torch.cuda.empty_cache()

    print(f'\nsaved {out_path}   total {hrs():.2f} h')
    # compact summary
    print('\nSUMMARY  R of re-ranking (rr) by level:')
    for d in ['cityflow_to_veri', 'veri_to_cityflow']:
        if d not in res: continue
        print(f'  {d}:')
        for lvl, v in res[d]['levels'].items():
            rr = v['retention']['rr']; aqe = v['retention']['aqe']
            print(f'    {lvl:<6} gallery {v["gallery_size"]:<6}  plain {v["target"]["plain"]:.2f}  '
                  f'R_aqe {aqe["R"]*100:6.0f}%  R_rr {rr["R"]*100:6.0f}%')


if __name__ == '__main__':
    main()
