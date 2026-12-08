"""
verify_veri_gem.py - two checks before the final resubmission (pure ASCII; download, do not paste).

Run from D:\\1paper\\code:
    python verify_veri_gem.py D:\\1paper\\VeRi D:\\2paper\\checkpoints

1) VeRi-776 training set: images on disk, entries in train_label.xml, identities, and what the
   paper's loader actually uses (37,745 / 575 in the paper vs the official 37,778 / 576).
2) GeM exponent p: the learned value in every checkpoint found under the given folders.
"""
import os, re, sys, glob
from collections import Counter

veri, ck_root = sys.argv[1], sys.argv[2]

# ---------------- 1) VeRi ----------------
print('=' * 60, '\nVeRi-776 training set')
tr = os.path.join(veri, 'image_train')
disk = {f for f in os.listdir(tr) if f.lower().endswith('.jpg')}
raw = open(os.path.join(veri, 'train_label.xml'), 'rb').read()
items = re.findall(rb'<Item[^>]*>', raw)
lab = {}
for it in items:
    n = re.search(rb'imageName="([^"]+)"', it); v = re.search(rb'vehicleID="(\d+)"', it)
    if n and v: lab[n.group(1).decode()] = v.group(1).decode().zfill(4)
print('jpg files in image_train      :', len(disk))
print('<Item> entries in train_label :', len(items), '(parsed', len(lab), ')')
print('identities in train_label     :', len(set(lab.values())))
ids_disk = Counter(f.split('_')[0] for f in disk)
print('identities by filename (disk) :', len(ids_disk))
d_not_x = sorted(disk - set(lab)); x_not_d = sorted(set(lab) - disk)
print('on disk but not in xml        :', len(d_not_x), d_not_x[:8])
print('in xml but not on disk        :', len(x_not_d), x_not_d[:8])
lost_ids = sorted(set(ids_disk) - set(lab.values()))
print('identities on disk, none in xml:', lost_ids, [ids_disk[i] for i in lost_ids])
try:
    from datasets import load_reid_dataset
    d = load_reid_dataset('veri', root=veri)
    pids = [x[1] for x in d['train']]
    print('paper loader: train', len(d['train']), '| identities', len(set(pids)),
          '| query', len(d['query']), '| gallery', len(d['gallery']))
except Exception as e:
    print('paper loader not run:', e)

# ---------------- 2) GeM p ----------------
print('=' * 60, '\nGeM exponent p in checkpoints')
import torch
paths = sorted(set(glob.glob(os.path.join(ck_root, '*.pt')) +
                   glob.glob(os.path.join(ck_root, '*', '*.pt'))))
vals = []
for pth in paths:
    try:
        c = torch.load(pth, map_location='cpu', weights_only=False)
        sd = c.get('model', c.get('state_dict', c)) if isinstance(c, dict) else c
        ks = [k for k in sd if k.lower().endswith('.p') or k.lower() in ('p', 'gem_p') or ('gem' in k.lower() and sd[k].numel() <= 4)]
        for k in ks:
            v = sd[k].float().flatten().tolist()
            vals += v
            print(f'{os.path.basename(pth):<55} {k:<25} {[round(x, 3) for x in v]}')
        if not ks: print(f'{os.path.basename(pth):<55} (no GeM parameter found)')
    except Exception as e:
        print(f'{os.path.basename(pth):<55} skipped: {str(e)[:60]}')
if vals:
    print(f'\nGeM p over {len(vals)} values: min {min(vals):.3f}  max {max(vals):.3f}')
