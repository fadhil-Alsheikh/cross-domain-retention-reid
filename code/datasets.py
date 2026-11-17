"""
مرحلة 1 — قارئ الداتا الموحّد
================================
كلاس واحد يقرأ VeRi-776 / CityFlow (crops) / Market-1501 بواجهة موحّدة.

كل قارئ يرجّع قائمة من:
    (image_path, pid, camid, dsid)

نقاط حرجة عولجت:
  • VeRi: الكاميرات تُقرأ من XML بترميز gb2312 (الـ ET الافتراضي ينهار عليه)
  • VeRi: التقييم يحتاج جدول jk (junk = نفس الكاميرا) للـ mAP الصحيح
  • Market: كاميرا من اسم الملف (c1s1)، pid=-1 يعني distractor (يُستبعد من التدريب)
  • CityFlow: من الـ crops المستخرجة (id_cam_frame)

التشغيل (Windows / VS Code): عدّل المسارات بأعلى الملف واضغط Run.
"""

import re
from pathlib import Path

# ══════════════════════════════════════════════════════════════
# ⚙️ عدّل هذي المسارات — ثم اضغط Run للاختبار
# ══════════════════════════════════════════════════════════════
VERI_ROOT     = r"D:/1paper/VeRi"                 # فيه image_train/ image_query/ image_test/ + xml
CITYFLOW_ROOT = r"D:/1paper/cityflow_reid"        # مخرج مرحلة 0
MARKET_ROOT   = r"C:/1paper/Market-1501/Market-1501-v15.09.15"
# ══════════════════════════════════════════════════════════════

IMG_EXT = {'.jpg', '.jpeg', '.png'}


# ─────────────────────────────────────────────────────────────
# VeRi-776
# ─────────────────────────────────────────────────────────────
def read_veri_xml(xml_path):
    """يقرأ VeRi XML بأمان مهما كان الترميز أو ترتيب الحقول.

    يجرّب عدة ترميزات (gb2312 قد لا يكون مثبّتاً على كل نظام).
    يستخرج الحقول بشكل مستقل عن ترتيبها (attribute order-independent).

    يرجّع: list[(imageName, vehicleID:int, cameraID:int)]
    """
    with open(xml_path, 'rb') as f:
        raw = f.read()

    # جرّب ترميزات متعددة بالترتيب
    text = None
    for enc in ('gb2312', 'gbk', 'gb18030', 'utf-8', 'latin-1'):
        try:
            text = raw.decode(enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    if text is None:
        text = raw.decode('utf-8', errors='replace')

    items = []
    # نلتقط كل <Item .../> ثم نستخرج الحقول منه بشكل مستقل عن الترتيب
    for item_match in re.finditer(r'<Item\b([^>]*)/?>', text):
        attrs = item_match.group(1)
        name = re.search(r'imageName="([^"]+)"', attrs)
        vid  = re.search(r'vehicleID="0*(\d+)"', attrs)
        cam  = re.search(r'cameraID="c?0*(\d+)"', attrs)
        if name and vid and cam:
            items.append((name.group(1), int(vid.group(1)),
                          int(cam.group(1))))
    return items


def _parse_veri_filename(stem):
    """fallback: يقرأ من اسم الملف 0001_c001_... → (pid=1, cam=1)."""
    m = re.match(r'(\d+)_c(\d+)', stem)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def load_veri(root, dsid=0):
    """يحمّل VeRi train/query/gallery.

    Returns: dict مع مفاتيح train/query/gallery، كل واحد قائمة
             (path, pid, camid, dsid). و query/gallery فيهم camid
             للتقييم (استبعاد نفس الكاميرا).
    """
    root = Path(root)
    train_xml = root / 'train_label.xml'
    test_xml  = root / 'test_label.xml'

    out = {'train': [], 'query': [], 'gallery': []}

    # train: من XML
    train_dir = root / 'image_train'
    raw = read_veri_xml(train_xml) if train_xml.exists() else []

    # fallback: لو XML فشل أو فاضي، اقرأ من أسماء الملفات مباشرة
    if not raw and train_dir.is_dir():
        print('[VeRi] XML فاضي/مفقود — قراءة من أسماء الملفات')
        for p in sorted(train_dir.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            pid, cam = _parse_veri_filename(p.stem)
            if pid is not None:
                raw.append((p.name, pid, cam))

    if raw:
        # relabel الهويات لتكون متصلة 0..N-1 (مطلوب للـ classifier)
        pids = sorted({v for _, v, _ in raw})
        p2l = {p: i for i, p in enumerate(pids)}
        for name, vid, cam in raw:
            out['train'].append(
                (str(train_dir / name), p2l[vid], cam, dsid))

        # تشخيص: تأكد أن أول صورة موجودة فعلاً على القرص
        if out['train']:
            first_path = Path(out['train'][0][0])
            if not first_path.exists():
                print(f'⚠ [VeRi] المسار المبني غير موجود: {first_path}')
                print(f'  محتوى image_train (عيّنة): '
                      f'{[p.name for p in list(train_dir.iterdir())[:2]] if train_dir.is_dir() else "المجلد مفقود"}')

    # query + gallery: من XML أيضاً (test_label.xml) + image_query
    if test_xml.exists():
        gallery_dir = root / 'image_test'
        query_dir   = root / 'image_query'
        gallery_raw = read_veri_xml(test_xml)
        # الـ gallery = كل test images
        for name, vid, cam in gallery_raw:
            out['gallery'].append(
                (str(gallery_dir / name), vid, cam, dsid))
        # الـ query = الصور في image_query (أسماؤها subset من test)
        # نقرأ أسماء query من المجلد ونطابق الـ vehicleID/cam من XML
        name2meta = {name: (vid, cam) for name, vid, cam in gallery_raw}
        if query_dir.is_dir():
            for p in sorted(query_dir.iterdir()):
                if p.suffix.lower() not in IMG_EXT:
                    continue
                # اسم query قد لا يكون في test XML — نحلل من الاسم كاحتياط
                if p.name in name2meta:
                    vid, cam = name2meta[p.name]
                else:
                    m = re.match(r'(\d+)_c(\d+)', p.stem)
                    vid = int(m.group(1)) if m else -1
                    cam = int(m.group(2)) if m else 0
                out['query'].append((str(p), vid, cam, dsid))

    return out


# ─────────────────────────────────────────────────────────────
# CityFlow (crops من مرحلة 0)
# ─────────────────────────────────────────────────────────────
def _parse_cityflow_name(stem):
    """يدعم صيغتين:
       الجديدة: 000123_s02_005_000042 → (pid=123, cam=5, scene=2)
       القديمة: 000123_005_000042      → (pid=123, cam=5, scene=0)
    """
    parts = stem.split('_')
    # الجديدة: الجزء الثاني يبدأ بـ s
    if len(parts) >= 4 and parts[1].startswith('s'):
        pid = int(parts[0])
        scene = int(parts[1][1:])   # s02 → 2
        cam = int(parts[2])
        return pid, cam, scene
    # القديمة
    if len(parts) >= 2:
        return int(parts[0]), int(parts[1]), 0
    return None, None, None


def load_cityflow(root, dsid=1, return_scene_map=False):
    root = Path(root)
    out = {'train': [], 'query': [], 'gallery': []}
    scene_map = {}   # {path: scene_id}

    # train
    train_dir = root / 'image_train'
    raw = []
    if train_dir.is_dir():
        for p in sorted(train_dir.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            pid, cam, scene = _parse_cityflow_name(p.stem)
            if pid is not None:
                raw.append((str(p), pid, cam))
                scene_map[str(p)] = scene
    # relabel
    pids = sorted({pid for _, pid, _ in raw})
    p2l = {p: i for i, p in enumerate(pids)}
    out['train'] = [(path, p2l[pid], cam, dsid) for path, pid, cam in raw]

    # query / gallery (بدون relabel — التقييم يحتاج الهويات الأصلية)
    for split, folder in [('query', 'image_query'),
                          ('gallery', 'image_test')]:
        d = root / folder
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.suffix.lower() not in IMG_EXT:
                    continue
                pid, cam, scene = _parse_cityflow_name(p.stem)
                if pid is not None:
                    out[split].append((str(p), pid, cam, dsid))
                    scene_map[str(p)] = scene
    if return_scene_map:
        return out, scene_map
    return out


# ─────────────────────────────────────────────────────────────
# Market-1501
# ─────────────────────────────────────────────────────────────
def _parse_market_name(stem):
    """0001_c1s1_000151_01 → (pid=1, cam=1)
       -1_c1s1_... → distractor (pid=-1)
       0000_... → junk
    """
    m = re.match(r'(-?\d+)_c(\d+)', stem)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def load_market(root, dsid=0):
    root = Path(root)
    out = {'train': [], 'query': [], 'gallery': []}

    folders = {'train': 'bounding_box_train',
               'query': 'query',
               'gallery': 'bounding_box_test'}

    for split, folder in folders.items():
        d = root / folder
        if not d.is_dir():
            continue
        raw = []
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            pid, cam = _parse_market_name(p.stem)
            if pid is None:
                continue
            # التدريب: استبعاد distractors (pid=-1) و junk (pid=0)
            if split == 'train' and pid <= 0:
                continue
            raw.append((str(p), pid, cam))

        if split == 'train':
            pids = sorted({pid for _, pid, _ in raw})
            p2l = {p: i for i, p in enumerate(pids)}
            out['train'] = [(path, p2l[pid], cam, dsid)
                            for path, pid, cam in raw]
        else:
            out[split] = [(path, pid, cam, dsid)
                          for path, pid, cam in raw]
    return out


# ─────────────────────────────────────────────────────────────
# واجهة موحّدة
# ─────────────────────────────────────────────────────────────
_LOADER_FN = {
    'veri':     load_veri,
    'cityflow': load_cityflow,
    'market':   load_market,
}

# مسارات افتراضية (تُستخدم فقط لو ما مُرّر root صراحة)
_DEFAULT_ROOT = {
    'veri':     VERI_ROOT,
    'cityflow': CITYFLOW_ROOT,
    'market':   MARKET_ROOT,
}


def load_reid_dataset(name, dsid=0, root=None, return_scene_map=False):
    """يقرأ داتاسيت. لو root=None يستخدم المسار الافتراضي.

    على Kaggle/4060: مرّر root من CFG صراحة، مثلاً:
        load_reid_dataset('veri', root=CFG.veri_root)

    return_scene_map: لـ CityFlow فقط — يرجّع (data, scene_map).
                      لغيره scene_map فارغ.
    """
    fn = _LOADER_FN[name]
    if root is None:
        root = _DEFAULT_ROOT[name]
    if name == 'cityflow' and return_scene_map:
        return fn(root, dsid=dsid, return_scene_map=True)
    data = fn(root, dsid=dsid)
    if return_scene_map:
        return data, {}
    return data


def _summarize(name, data):
    def stats(split):
        items = data[split]
        if not items:
            return '—'
        pids = {x[1] for x in items}
        cams = {x[2] for x in items}
        return f'{len(items)} صورة، {len(pids)} هوية، {len(cams)} كاميرا'
    print(f'\n[{name}]')
    for s in ('train', 'query', 'gallery'):
        print(f'  {s:8s}: {stats(s)}')


def _check_paths_exist(name, data, n=3):
    """يتأكد أن أول n مسارات فعلاً موجودة على القرص."""
    missing = 0
    for split in ('train', 'query', 'gallery'):
        for path, *_ in data[split][:n]:
            if not Path(path).exists():
                missing += 1
                print(f'  ⚠ مفقود: {path}')
    if missing == 0:
        print(f'  ✓ عيّنة المسارات موجودة على القرص')


def main():
    print('='*55)
    print('اختبار قارئ الداتا الموحّد')
    print('='*55)

    for name in ('veri', 'cityflow', 'market'):
        root = _DEFAULT_ROOT[name]
        if not Path(root).is_dir():
            print(f'\n[{name}] ⚠ المسار غير موجود: {root}')
            print(f'         عدّل {name.upper()}_ROOT بأعلى الملف')
            continue
        data = load_reid_dataset(name)
        _summarize(name, data)
        _check_paths_exist(name, data)

    print('\n' + '='*55)
    print('تم. راجع الأرقام: هل الهويات والكاميرات منطقية؟')
    print('VeRi المتوقع: train ~576 هوية/20 كام، gallery 200/19')
    print('Market المتوقع: train 751 هوية/6 كام، query 750/6')
    print('='*55)


if __name__ == '__main__':
    main()
