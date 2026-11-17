"""
msmt17_loader.py — تحميل MSMT17 بنفس صيغة باقي الداتاسيتات
============================================================
يُستخدم كهدف فقط (zero-shot) في تجربة Market-1501 → MSMT17.

البنية المتوقعة (MSMT17_V1 أو V2):
    MSMT17_V1/
        train/   test/                 (V2: mask_train_v2/  mask_test_v2/)
        list_train.txt  list_val.txt  list_query.txt  list_gallery.txt

كل سطر بالقوائم:   0000/0000_000_01_0303morning_0015_0.jpg 0
                    (مسار نسبي)                              (pid)
الكاميرا = الجزء الثالث من اسم الملف (01..15).

الاستخدام:
    import msmt17_loader; msmt17_loader.register()
    data = load_reid_dataset('msmt17', root=r'C:/1paper/MSMT17_V1')
وأضف بـ config.py:   self.msmt17_root = rf'{base}/MSMT17_V1'
"""
import os
from pathlib import Path


def _read_list(root, list_name, img_dir, dsid, relabel=False):
    items = []
    with open(os.path.join(root, list_name), 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel, pid = line.split(' ')
            pid = int(pid)
            cam = int(Path(rel).stem.split('_')[2])      # 01..15
            items.append((os.path.join(root, img_dir, rel), pid, cam, dsid))
    if relabel:
        pids = sorted({p for _, p, _, _ in items})
        p2l = {p: i for i, p in enumerate(pids)}
        items = [(path, p2l[p], c, d) for path, p, c, d in items]
    return items


def load_msmt17(root, dsid=0):
    root = str(root)
    v2 = os.path.isdir(os.path.join(root, 'mask_train_v2'))
    tr_dir = 'mask_train_v2' if v2 else 'train'
    te_dir = 'mask_test_v2' if v2 else 'test'
    out = {
        # التدريب (train + val) — غير مستخدم في تجربة الهدف، موجود للاكتمال
        'train': (_read_list(root, 'list_train.txt', tr_dir, dsid) +
                  _read_list(root, 'list_val.txt', tr_dir, dsid)),
        'query': _read_list(root, 'list_query.txt', te_dir, dsid),
        'gallery': _read_list(root, 'list_gallery.txt', te_dir, dsid),
    }
    # relabel للتدريب فقط
    pids = sorted({p for _, p, _, _ in out['train']})
    p2l = {p: i for i, p in enumerate(pids)}
    out['train'] = [(path, p2l[p], c, d) for path, p, c, d in out['train']]
    return out


def register():
    """يضيف 'msmt17' إلى datasets.load_reid_dataset بدون تعديل الملف الأصلي."""
    import datasets
    datasets._LOADER_FN['msmt17'] = load_msmt17
    datasets._DEFAULT_ROOT.setdefault('msmt17', r'C:/1paper/MSMT17_V1')


if __name__ == '__main__':
    import sys
    d = load_msmt17(sys.argv[1] if len(sys.argv) > 1 else r'C:/1paper/MSMT17_V1')
    for k, v in d.items():
        print(f'{k:8s}: {len(v):6d} صورة، {len({x[1] for x in v}):5d} هوية، '
              f'{len({x[2] for x in v}):3d} كاميرا')
    print('المتوقع: query 11,659 / gallery 82,161 / 3,060 هوية اختبار / 15 كاميرا')
