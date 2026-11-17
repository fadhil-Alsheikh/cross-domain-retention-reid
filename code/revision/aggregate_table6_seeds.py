"""
aggregate_table6_seeds.py — يجمع نتائج البذور لجدول 6
=====================================================
يقرأ table6_{src}_to_{tgt}_seed{N}.json من مجلد table6_seeds ويطلع لكل مكوّن:
  • Δin و Δcross و R لكل بذرة (مع فترة bootstrap للاستعلامات)
  • متوسط ± انحراف معياري عبر البذور (عدم يقين التدريب)
  • R من متوسط الدلتات، ومدى R بين البذور
  • هل إشارة Δcross ثابتة عبر كل البذور
  • ترتيب المكوّنات حسب R بكل بذرة + Spearman بين ترتيب Δin وترتيب Δcross
يحفظ table6_seeds_summary.json

التشغيل:  python aggregate_table6_seeds.py [--dir مسار_المجلد]
"""
import os, glob, json, argparse
import numpy as np

COMPONENTS = ['Triplet', 'Circle', 'CDCL', 'SIE', 'MixStyle']
POSTPROC = ['baseline_aqe', 'baseline_rr', 'baseline_aqe_rr']


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=None)
    args = ap.parse_args()
    if args.dir is None:
        try:
            from config import CFG
            args.dir = os.path.join(CFG.output_dir, 'table6_seeds')
        except Exception:
            args.dir = 'table6_seeds'

    runs = {}
    for f in sorted(glob.glob(os.path.join(args.dir, 'table6_*_seed*.json'))):
        r = json.load(open(f, encoding='utf-8'))
        runs.setdefault((r['source'], r['target']), []).append(r)

    summary = {}
    for (src, tgt), rs in runs.items():
        rs = sorted(rs, key=lambda r: r['seed'])
        seeds = [r['seed'] for r in rs]
        print(f'\n{"=" * 92}\n{src} → {tgt}   seeds {seeds}')
        print(f'baseline mAP_in  : ' + '  '.join(f'{r["baseline_mAP_in"]:.2f}' for r in rs))
        print(f'baseline mAP_cross: ' + '  '.join(f'{r["baseline_mAP_cross"]:.2f}' for r in rs))
        print(f'{"component":<16}{"Δin mean±SD":>16}{"Δcross mean±SD":>18}{"R(mean)":>9}'
              f'{"R per seed":>22}   sign Δcross')
        block = {'seeds': seeds, 'components': {}}
        present = [k for k in COMPONENTS + POSTPROC if all(k in r['components'] for r in rs)]
        for k in present:
            di = np.array([r['components'][k]['delta_in'] for r in rs])
            dx = np.array([r['components'][k]['delta_cross'] for r in rs])
            per_seed = []
            for r in rs:
                c = r['components'][k]
                per_seed.append({'seed': r['seed'], 'delta_in': c['delta_in'],
                                 'delta_in_sigma': c['delta_in_sigma'],
                                 'delta_cross': c['delta_cross'],
                                 'delta_cross_ci95': c['delta_cross_ci95'],
                                 'R': c['R'], 'R_ci95': c['R_ci95'],
                                 'admitted_3sigma': c['admitted_3sigma'],
                                 'mAP_in': c['mAP_in'], 'mAP_cross': c['mAP_cross']})
            sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else float('nan')
            admitted_all = all(p['admitted_3sigma'] for p in per_seed)
            R_mean = float(dx.mean() / di.mean()) if (abs(di.mean()) >= 0.1 and admitted_all) else None
            Rs = [p['R'] for p in per_seed if p['admitted_3sigma'] and p['R'] is not None]
            sign = ('+' if (dx > 0).all() else '−' if (dx < 0).all() else 'mixed')
            block['components'][k] = {
                'delta_in_mean': float(di.mean()), 'delta_in_sd_seeds': sd(di),
                'delta_cross_mean': float(dx.mean()), 'delta_cross_sd_seeds': sd(dx),
                'R_of_means': R_mean,
                'R_min': (min(Rs) if Rs else None), 'R_max': (max(Rs) if Rs else None),
                'admitted_all_seeds': admitted_all,
                'delta_cross_sign_consistent': sign, 'per_seed': per_seed}
            Rtxt = f'{R_mean * 100:.0f}%' if R_mean is not None else '—'
            Rps = ' '.join(f'{p["R"] * 100:.0f}%' if (p['R'] is not None and p['admitted_3sigma'])
                           else '—' for p in per_seed)
            print(f'{k:<16}{di.mean():>+8.2f} ±{sd(di):>5.2f}{dx.mean():>+10.2f} ±{sd(dx):>5.2f}'
                  f'{Rtxt:>9}{Rps:>22}   {sign}')

        # ترتيب المكوّنات المدرّبة بكل بذرة
        ranks = []
        for r in rs:
            comps = [k for k in COMPONENTS if k in present]
            di = [r['components'][k]['delta_in'] for k in comps]
            dx = [r['components'][k]['delta_cross'] for k in comps]
            order = [comps[i] for i in np.argsort(dx)[::-1]]
            ranks.append({'seed': r['seed'], 'order_by_delta_cross': order,
                          'spearman_in_vs_cross': spearman(di, dx)})
            print(f'  seed {r["seed"]}: ترتيب Δcross = {" > ".join(order)}   '
                  f'Spearman(Δin, Δcross) = {ranks[-1]["spearman_in_vs_cross"]:+.2f}')
        block['rankings'] = ranks
        summary[f'{src}_to_{tgt}'] = block

    out = os.path.join(args.dir, 'table6_seeds_summary.json')
    json.dump(summary, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\n✅ انحفظ: {out}')


if __name__ == '__main__':
    main()
