"""
aggregate_seeds.py — تجميع نتائج البذور (جدول 6 بالمتوسط ± الانحراف المعياري)
=============================================================================
يقرأ كل ملفات retention_{src}_to_{tgt}_seed*.json ويطبع لكل مكوّن:
    Δ_in, Δ_cross: المتوسط ± الانحراف المعياري عبر البذور
    R: محسوب من المتوسطات (mean Δ_cross / mean Δ_in) + مدى R عبر البذور
    sign: كم بذرة أعطت نفس إشارة R (مثلاً 3/3)

الملف الأصلي retention_{src}_to_{tgt}.json (بدون seed) يُحسب كبذرة 42
لو ملف seed42 غير موجود — لأنه دُرِّب بـ PKSampler(seed=42).

التشغيل:
    python aggregate_seeds.py                      # كل الاتجاهات الموجودة
    python aggregate_seeds.py --dir D:/2paper/checkpoints
"""
import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict

COMPONENTS = ['Triplet', 'Circle', 'CDCL', 'SIE', 'AQE+RR']


def mean_std(v):
    v = [x for x in v if x is not None and not math.isnan(x)]
    if not v:
        return float('nan'), float('nan'), 0
    m = sum(v) / len(v)
    s = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
    return m, s, len(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=None)
    args = ap.parse_args()
    d = args.dir
    if d is None:
        from config import CFG
        d = CFG.output_dir

    runs = defaultdict(dict)          # (src,tgt) -> {seed: table}
    for f in glob.glob(os.path.join(d, 'retention_*_to_*_seed*.json')):
        m = re.search(r'retention_(\w+?)_to_(\w+?)_seed(\d+)\.json$', f)
        runs[(m.group(1), m.group(2))][int(m.group(3))] = json.load(open(f, encoding='utf-8'))
    for f in glob.glob(os.path.join(d, 'retention_*_to_*.json')):
        if '_seed' in os.path.basename(f):
            continue
        m = re.search(r'retention_(\w+?)_to_(\w+?)\.json$', f)
        if m and 42 not in runs[(m.group(1), m.group(2))]:
            runs[(m.group(1), m.group(2))][42] = json.load(open(f, encoding='utf-8'))

    out = {}
    for (src, tgt), seeds in sorted(runs.items()):
        print(f'\n=== {src} → {tgt}   (seeds: {sorted(seeds)}) ===')
        print(f'{"Component":<9} {"Δ_in":>14} {"Δ_cross":>14} {"R(means)":>9} {"R range":>16} {"sign":>5}')
        res = {}
        for c in COMPONENTS:
            di = [t['components'][c]['delta_in'] for t in seeds.values() if c in t['components']]
            dx = [t['components'][c]['delta_cross'] for t in seeds.values() if c in t['components']]
            rs = [x / y for x, y in zip(dx, di) if y and abs(y) >= 0.1
                  and x is not None and not math.isnan(x)]
            mi, si, n = mean_std(di)
            mx, sx, _ = mean_std(dx)
            r_means = (mx / mi * 100) if (mi == mi and abs(mi) >= 0.1) else float('nan')
            sign = (f'{sum(1 for r in rs if (r > 0) == (r_means > 0))}/{len(rs)}'
                    if rs and r_means == r_means else '—')
            rng = (f'[{min(rs)*100:.0f}, {max(rs)*100:.0f}]%' if rs else '—')
            # شرط القبول: |mean Δ_in| ≥ 3 × (std عبر البذور)
            admitted = bool(n > 1 and abs(mi) >= 3 * si)
            print(f'{c:<9} {mi:+6.2f} ± {si:4.2f} {mx:+6.2f} ± {sx:4.2f} '
                  f'{r_means:8.0f}% {rng:>16} {sign:>5}' + ('' if admitted else '  (|Δin|<3σ)'))
            res[c] = {'delta_in_mean': mi, 'delta_in_std': si,
                      'delta_cross_mean': mx, 'delta_cross_std': sx,
                      'R_from_means_pct': r_means,
                      'R_per_seed_pct': [r * 100 for r in rs],
                      'n_seeds': n, 'admitted_3sigma': admitted}
        out[f'{src}_to_{tgt}'] = {'seeds': sorted(seeds), 'components': res}

    path = os.path.join(d, 'retention_seeds_summary.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\n💾 {path}')


if __name__ == '__main__':
    main()
