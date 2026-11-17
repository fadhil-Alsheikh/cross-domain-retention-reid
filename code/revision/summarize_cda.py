"""
summarize_cda.py — جدول تجارب حساسية CDA من ملفات joint_*.json
==============================================================
    python summarize_cda.py            (يقرأ من CFG.output_dir)
    python summarize_cda.py --dir D:/2paper/checkpoints
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument('--dir', default=None)
a = ap.parse_args()
d = a.dir
if d is None:
    from config import CFG
    d = CFG.output_dir
rows = [json.load(open(f, encoding='utf-8')) for f in sorted(glob.glob(os.path.join(d, 'joint_*.json')))]
hdr = f'{"tag":<14}{"λ":>5}{"γcam":>6}{"γds":>6}{"γnorm":>7}{"sampling":>13}  ' \
      f'{"VeRi mAP/R1 (plain)":>20}{"CF mAP/R1 (plain)":>20}{"VeRi mAP (RR)":>15}{"CF mAP (RR)":>13}'
print(hdr); print('-' * len(hdr))
for r in rows:
    f = lambda k: f'{r[k]["mAP"]:.2f}/{r[k]["r1"]:.2f}'
    print(f'{r["tag"]:<14}{r["lambda_cda"]:>5}{r["gamma_cam"]:>6}{r["gamma_ds"]:>6}{r["gamma_norm"]:>7}'
          f'{r["sampling"]:>13}  {f("veri_plain"):>20}{f("cityflow_plain"):>20}'
          f'{r["veri_rr"]["mAP"]:>15.2f}{r["cityflow_rr"]["mAP"]:>13.2f}')
