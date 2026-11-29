"""
eval_vehicleid.py - VehicleID as a third, unseen target (Table 7, R2-3).  Evaluation only, no training.

Run from the paper code folder (D:\\1paper\\code), next to run_table6_seeds.py:
    python eval_vehicleid.py --vid-root D:\\1paper\\VehicleID --t6-dir D:\\2paper\\checkpoints\\table6_seeds ^
        --legacy-dir D:\\2paper\\checkpoints --cda-dir D:\\2paper\\checkpoints\\cda_ablation ^
        --out D:\\2paper\\checkpoints\\vehicleid_eval

Protocol (standard VehicleID): for every test identity one image is drawn at random into the gallery and
the remaining images are queries; mAP and Rank-1 are averaged over 10 draws. The same 10 draws are used for
every model, so all comparisons are paired. VehicleID has no camera labels: camera id 0, alpha_cam = 0,
and no same-camera filtering.

Part A (Table 7): models of Table 6 (both directions, seeds 42/43/44, all trained components + MixStyle) and
post-processing on the baseline weights (Test-800 only). Delta_in comes from the per-query source AP arrays
saved by run_table6_seeds.py, so the paired bootstrap and the 3-sigma rule are the same as in Table 6.
Part B (R2-3): joint models of Table 5 (cda_ablation), compared with the joint model without CDA.

Resumes: per-model AP arrays are saved as .npy and reused after a restart.
"""
import os, sys, json, glob, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

from config import CFG
from train import ReIDImageDataset
from evaluate import average_query_expansion
import run_table6_seeds as R6          # applies the safe-SIE patch; provides RR, bootstrap, loader
from reid_model import ReIDModel

REPEATS = 10
LISTS = ['800', '2400']
PP_LIST = '800'
COMPONENTS = ['Triplet', 'Circle', 'CDCL', 'SIE', 'MixStyle']
DIRECTIONS = [('veri', 'cityflow'), ('cityflow', 'veri')]
SEEDS = [42, 43, 44]
JOINT_TAGS = ['nocda', 'cda_full', 'cda_noCam', 'cda_noDS', 'cda_noNorm',
              'nocda_s43', 'cda_full_s43', 'cda_noCam_s43', 'nocda_s44', 'cda_full_s44', 'cda_noCam_s44']
def joint_ref(t):
    return 'nocda' + (t[t.rfind('_s'):] if '_s4' in t else '')
_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
T0 = time.time()
hrs = lambda: (time.time() - T0) / 3600


# ---------------- data ----------------
def find_vehicleid(root):
    img_dir, lists = None, {}
    for cur, dirs, files in os.walk(root):
        if os.path.basename(cur) == 'image' and any(f.endswith('.jpg') for f in files[:50]):
            img_dir = cur
        for f in files:
            if f.startswith('test_list_') and f.endswith('.txt'):
                lists[f[len('test_list_'):-4]] = os.path.join(cur, f)
        if cur.count(os.sep) - root.count(os.sep) >= 4: dirs[:] = []
    if img_dir is None or not all(k in lists for k in LISTS):
        sys.exit(f'VehicleID not found under {root}: image dir = {img_dir}, lists = {sorted(lists)}')
    return img_dir, lists


def load_list(img_dir, path):
    items = []
    for line in open(path):
        p = line.split()
        if len(p) >= 2:
            items.append((os.path.join(img_dir, p[0] + '.jpg'), int(p[1]), 0, 0))
    missing = [x[0] for x in items[:200] if not os.path.exists(x[0])]
    if missing: sys.exit(f'missing images, e.g. {missing[0]}')
    return items


def make_draws(pids, repeats=REPEATS):
    """list of gallery-index arrays, one image per identity per draw (fixed RNG -> identical for all models)"""
    by = {}
    for i, p in enumerate(pids): by.setdefault(p, []).append(i)
    draws = []
    for r in range(repeats):
        rng = np.random.default_rng(1000 + r)
        draws.append(np.array(sorted(rng.choice(v) for v in by.values())))
    return draws


# ---------------- features / metrics ----------------
@torch.no_grad()
def extract(model, items, size):
    et = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(_M, _S)])
    ld = DataLoader(ReIDImageDataset(items, et, scene_map={}), batch_size=128, num_workers=CFG.num_workers)
    model.eval(); fs = []
    for imgs, pid, cam, dsid, scene in ld:
        imgs, c = imgs.to(CFG.device), cam.to(CFG.device)
        with torch.autocast('cuda', dtype=CFG.amp_dtype):
            f = model.extract(imgs, c, None, 0.0) + model.extract(torch.flip(imgs, dims=[3]), c, None, 0.0)
        fs.append(F.normalize(f.float()).cpu())
    return torch.cat(fs)


def ap_one_gallery(dist, q_true_col):
    """one gallery image per identity -> AP = 1 / rank of the true gallery image"""
    d_true = dist[np.arange(dist.shape[0]), q_true_col]
    rank = (dist < d_true[:, None]).sum(1) + 1
    return 1.0 / rank, (rank == 1).astype(float)


def eval_draws(feats, pids, draws, mode='plain'):
    """per-image AP and hit@1 averaged over the draws in which the image is a query"""
    n = len(pids); ap_sum = np.zeros(n); h_sum = np.zeros(n); cnt = np.zeros(n)
    for g in draws:
        qmask = np.ones(n, bool); qmask[g] = False; q = np.where(qmask)[0]
        col_of = {pids[j]: k for k, j in enumerate(g)}
        true_col = np.array([col_of[pids[i]] for i in q])
        qf, gf = feats[q], feats[g]
        if mode in ('aqe', 'aqe_rr'): qf, gf = average_query_expansion(qf, gf)
        if mode in ('plain', 'aqe'):
            dist = torch.cdist(qf.to(CFG.device), gf.to(CFG.device)).pow(2).cpu().numpy()
        else:
            try: dist = R6.re_ranking_lowmem(qf, gf, 20, 6, 0.3, device='cuda')
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); dist = R6.re_ranking_lowmem(qf, gf, 20, 6, 0.3, device='cpu')
        ap, h = ap_one_gallery(dist, true_col)
        ap_sum[q] += ap; h_sum[q] += h; cnt[q] += 1
    with np.errstate(invalid='ignore'):
        return ap_sum / cnt, h_sum / cnt


# ---------------- model loading ----------------
def find_ckpt(t6_dir, legacy_dir, src, tgt, name, seed):
    p = os.path.join(t6_dir, f'retention_{src}_to_{tgt}_{name}_seed{seed}.pt')
    if os.path.exists(p): return p
    p = os.path.join(legacy_dir, f'retention_{src}_to_{tgt}_{name}.pt')
    return p if (seed == 42 and os.path.exists(p)) else None


def load_any(path):
    """retention checkpoints carry their config; joint checkpoints are read from the state dict if needed"""
    c = torch.load(path, map_location='cpu', weights_only=False)
    sd = c['model'] if 'model' in c else c.get('state_dict', c)
    pe = next(v for k, v in sd.items() if k.endswith('pos_embed'))
    n = pe.shape[1] - 1; w = int(round((n / 2) ** 0.5)); size = tuple(c['size']) if 'size' in c else (2 * w * 16, w * 16)
    def emb(tag):
        ks = [k for k in sd if tag in k and k.endswith('weight') and sd[k].dim() == 2]
        return sd[ks[0]].shape[0] if ks else 0
    n_cam = c.get('num_cameras') or emb('E_cam') or 1
    n_sc = c['num_scenes'] if 'num_scenes' in c else emb('E_scene')
    n_cls = c.get('num_classes')
    if not n_cls:
        cand = [v.shape[0] for k, v in sd.items() if v.dim() == 2 and v.shape[1] == pe.shape[2]
                and v.shape[0] > 100 and 'E_' not in k and 'qkv' not in k and 'fc' not in k and 'proj' not in k]
        n_cls = max(cand)
    m = ReIDModel(num_classes=n_cls, num_cameras=n_cam, num_scenes=n_sc, backbone=c.get('backbone', 'vit_base_patch16_224'),
                  img_size=size, pretrained=False, grad_checkpoint=False)
    m.load_state_dict(sd)
    return m.to(CFG.device).eval(), size


def get_ap(cache, model_fn, data, draws_all, modes):
    """returns {(list, mode): (ap, hit)}; loads cached arrays when all exist"""
    keys = [(l, m) for l in data for m in modes if (m == 'plain' or l == PP_LIST)]
    paths = {k: (f'{cache}_{k[0]}_{k[1]}_ap.npy', f'{cache}_{k[0]}_{k[1]}_r1.npy') for k in keys}
    if all(os.path.exists(a) for a, _ in paths.values()):
        return {k: (np.load(a), np.load(b)) for k, (a, b) in paths.items()}
    model, size = model_fn()
    out = {}
    for l, items in data.items():
        f = extract(model, items, size); pids = np.array([x[1] for x in items])
        for m in modes:
            if m != 'plain' and l != PP_LIST: continue
            ap, h = eval_draws(f, pids, draws_all[l], m); out[(l, m)] = (ap, h)
            np.save(paths[(l, m)][0], ap); np.save(paths[(l, m)][1], h)
            print(f'      Test-{l} {m:<7} mAP {np.nanmean(ap) * 100:6.2f}  R1 {np.nanmean(h) * 100:6.2f}   [{hrs():.2f} h]', flush=True)
    del model; torch.cuda.empty_cache()
    return out


def boot_delta(a_base, a_comp, B=1000, seed=0):
    rng = np.random.default_rng(seed); v = ~np.isnan(a_base) & ~np.isnan(a_comp)
    d = (a_comp - a_base)[v] * 100
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return {'delta': float(d.mean()), 'sigma': float(b.std(ddof=1)),
            'ci95': [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vid-root', required=True)
    ap.add_argument('--t6-dir', required=True)
    ap.add_argument('--legacy-dir', required=True)
    ap.add_argument('--cda-dir', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--skip-joint', action='store_true')
    ap.add_argument('--joint-only', action='store_true', help='skip Part A (Table 7), evaluate the joint models only')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache_dir = os.path.join(a.out, 'ap'); os.makedirs(cache_dir, exist_ok=True)
    img_dir, lists = find_vehicleid(a.vid_root)
    data = {l: load_list(img_dir, lists[l]) for l in LISTS}
    for l, it in data.items():
        print(f'VehicleID Test-{l}: {len(it)} images, {len({x[1] for x in it})} identities')
    draws = {l: make_draws([x[1] for x in it]) for l, it in data.items()}

    # ---------- Part A: models of Table 6 ----------
    for src, tgt in ([] if a.joint_only else DIRECTIONS):
        for seed in SEEDS:
            tag = f'{src}_to_{tgt}_seed{seed}'; res_path = os.path.join(a.out, f'vehicleid_{tag}.json')
            print(f'\n{"=" * 70}\n{src} -> {tgt}  seed {seed}   [{hrs():.2f} h]', flush=True)
            base_ck = find_ckpt(a.t6_dir, a.legacy_dir, src, tgt, 'baseline', seed)
            if base_ck is None: print('  baseline checkpoint missing, skipped'); continue
            print('  baseline'); A = {'baseline': get_ap(os.path.join(cache_dir, f'{tag}_baseline'),
                                                         lambda: load_any(base_ck), data, draws, ['plain', 'aqe', 'rr', 'aqe_rr'])}
            for name in COMPONENTS:
                ck = find_ckpt(a.t6_dir, a.legacy_dir, src, tgt, name, seed)
                if ck is None: print(f'  {name}: checkpoint missing, skipped'); continue
                print(f'  {name}')
                A[name] = get_ap(os.path.join(cache_dir, f'{tag}_{name}'), lambda ck=ck: load_any(ck), data, draws, ['plain'])
            # paired bootstrap: in-domain from Table 6 AP arrays, cross on VehicleID
            rows = {'_baseline': {f'test{l}': {'mAP': float(np.nanmean(A['baseline'][(l, 'plain')][0]) * 100),
                                               'R1': float(np.nanmean(A['baseline'][(l, 'plain')][1]) * 100)} for l in LISTS}}
            ap_in = lambda key: np.load(os.path.join(a.t6_dir, f'ap_{tag}_{key}_in.npy'))
            for name in [n for n in COMPONENTS if n in A] + ['baseline_aqe', 'baseline_rr', 'baseline_aqe_rr']:
                try: b_in, c_in = ap_in('baseline'), ap_in(name)
                except FileNotFoundError: print(f'  no Table 6 AP array for {name}'); continue
                r = {}
                for l in LISTS:
                    if name.startswith('baseline_'):
                        if l != PP_LIST: continue
                        bx, cx = A['baseline'][(l, 'plain')][0], A['baseline'][(l, name[len('baseline_'):])][0]
                    else:
                        bx, cx = A['baseline'][(l, 'plain')][0], A[name][(l, 'plain')][0]
                    r[f'test{l}'] = R6.paired_bootstrap(b_in, c_in, bx, cx)
                    r[f'test{l}']['mAP_cross'] = float(np.nanmean(cx) * 100)
                rows[name] = r
            json.dump({'source': src, 'target': 'vehicleid', 'seed': seed, 'repeats': REPEATS, 'alpha_cam': 0.0,
                       'components': rows}, open(res_path, 'w', encoding='utf-8'), indent=2)
            print(f'  saved {res_path}')
            for name, r in rows.items():
                if name.startswith('_'): continue
                for l, v in r.items():
                    Rt = f"{v['R'] * 100:.0f}%" if v['R'] is not None and v['admitted_3sigma'] else 'n.r.'
                    print(f"    {name:<16} {l:<9} d_in {v['delta_in']:+.2f}  d_vid {v['delta_cross']:+.2f} "
                          f"[{v['delta_cross_ci95'][0]:+.2f}, {v['delta_cross_ci95'][1]:+.2f}]  R {Rt}")

    # ---------- summary over seeds ----------
    summ = {}
    for src, tgt in DIRECTIONS:
        d = f'{src}_to_vehicleid'; summ[d] = {}
        files = [os.path.join(a.out, f'vehicleid_{src}_to_{tgt}_seed{s}.json') for s in SEEDS]
        js = [json.load(open(f)) for f in files if os.path.exists(f)]
        names = sorted({k for j in js for k in j['components'] if not k.startswith('_')})
        for name in names:
            for l in LISTS:
                per = [j['components'][name][f'test{l}'] for j in js if f'test{l}' in j['components'].get(name, {})]
                if not per: continue
                din = np.array([p['delta_in'] for p in per]); dx = np.array([p['delta_cross'] for p in per])
                adm = [p['admitted_3sigma'] for p in per]
                Rs = [p['delta_cross'] / p['delta_in'] for p in per if p['admitted_3sigma']]
                summ[d].setdefault(name, {})[f'test{l}'] = {
                    'n_seeds': len(per), 'delta_in_mean': float(din.mean()), 'delta_cross_mean': float(dx.mean()),
                    'delta_cross_sd': float(dx.std(ddof=1)) if len(dx) > 1 else None,
                    'R_of_means': float(dx.mean() / din.mean()) if all(adm) and len(adm) == 3 else None,
                    'R_min': float(min(Rs)) if Rs else None, 'R_max': float(max(Rs)) if Rs else None,
                    'n_admitted': int(sum(adm)), 'sign_consistent': bool(np.all(dx > 0) or np.all(dx < 0))}
    json.dump(summ, open(os.path.join(a.out, 'vehicleid_summary.json'), 'w'), indent=2)
    print('\nSUMMARY (Test-800):')
    for d, comps in summ.items():
        print(f'  {d}')
        for name, v in comps.items():
            v = v.get('test800')
            if not v: continue
            Rt = f"{v['R_of_means'] * 100:.0f}%" if v['R_of_means'] is not None else '-'
            sd = f"{v['delta_cross_sd']:.2f}" if v['delta_cross_sd'] is not None else '-'
            print(f"    {name:<16} d_vid {v['delta_cross_mean']:+.2f} +/- {sd}   R {Rt}   admitted {v['n_admitted']}/{v['n_seeds']}")

    # ---------- Part B: joint models (unseen target for CDA) ----------
    if a.cda_dir and not a.skip_joint:
        print(f'\n{"=" * 70}\njoint models on VehicleID   [{hrs():.2f} h]')
        J = {}
        for t in JOINT_TAGS:
            p = os.path.join(a.cda_dir, f'joint_{t}.pt')
            if not os.path.exists(p): print(f'  {t}: no checkpoint'); continue
            print(f'  {t}')
            try: J[t] = get_ap(os.path.join(cache_dir, f'joint_{t}'), lambda p=p: load_any(p), data, draws, ['plain'])
            except Exception as e: print(f'  {t}: could not load ({e})')
        out = {}
        for t, v in J.items():
            out[t] = {}
            for l in LISTS:
                out[t][f'test{l}'] = {'mAP': float(np.nanmean(v[(l, 'plain')][0]) * 100),
                                      'R1': float(np.nanmean(v[(l, 'plain')][1]) * 100)}
                ref = joint_ref(t)
                if t != ref and ref in J:
                    out[t][f'test{l}']['vs_nocda'] = boot_delta(J[ref][(l, 'plain')][0], v[(l, 'plain')][0])
                    out[t][f'test{l}']['reference'] = ref
        seeds_summary = {}
        for base in ['cda_full', 'cda_noCam']:
            for l in LISTS:
                ds = [out[t][f'test{l}']['vs_nocda']['delta'] for t in [base, base + '_s43', base + '_s44']
                      if t in out and 'vs_nocda' in out[t][f'test{l}']]
                if len(ds) == 3:
                    seeds_summary.setdefault(base, {})[f'test{l}'] = {'per_seed': ds, 'mean': float(np.mean(ds)), 'sd': float(np.std(ds, ddof=1))}
        out['_seeds_summary'] = seeds_summary
        json.dump(out, open(os.path.join(a.out, 'vehicleid_joint.json'), 'w'), indent=2)
        for base, v in seeds_summary.items():
            for l, x in v.items():
                print(f"    3-seed {base:<10} {l}: delta vs nocda {x['mean']:+.2f} +/- {x['sd']:.2f}  per seed {[round(y, 2) for y in x['per_seed']]}")
        for t, v in out.items():
            if t.startswith('_'): continue
            s = '  '.join(f"T{l[4:]} {x['mAP']:.2f}" + (f" ({x['vs_nocda']['delta']:+.2f})" if 'vs_nocda' in x else '')
                          for l, x in v.items())
            print(f'    {t:<11} {s}')
    print(f'\nDONE  {hrs():.2f} h')


if __name__ == '__main__':
    main()
