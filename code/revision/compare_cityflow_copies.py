# compare_cityflow_copies.py — يقارن نسخة التدريب (C) ويه الاستخراج الكامل (D)
# يطلع: الهويات الناقصة، توزيعها على المشاهد، وهل query/gallery متطابقة بالـ hash
import os, json, hashlib, collections

TRAIN_COPY = r"C:\1paper\cityflow_reid_v3"   # نسخة التدريب (490 هوية)
FULL_COPY  = r"D:\1paper\cityflow_reid_v3"   # الاستخراج الكامل (533 هوية)
OUT = os.path.join(TRAIN_COPY, "copy_comparison.json")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def listing(root, split):
    d = os.path.join(root, split)
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".png")))

report = {"train_copy": TRAIN_COPY, "full_copy": FULL_COPY}

# ── train ──
a, b = set(listing(TRAIN_COPY, "image_train")), set(listing(FULL_COPY, "image_train"))
only_full, only_train = sorted(b - a), sorted(a - b)
ids_a, ids_b = {f.split("_")[0] for f in a}, {f.split("_")[0] for f in b}
missing_ids = sorted(ids_b - ids_a)
partial_ids = sorted({f.split("_")[0] for f in only_full} & ids_a)
scen = collections.Counter(f.split("_")[1] for f in only_full)
print(f"train: نسخة التدريب {len(a)} صورة / {len(ids_a)} هوية  |  الكاملة {len(b)} صورة / {len(ids_b)} هوية")
print(f"صور بالكاملة وما بنسخة التدريب: {len(only_full)}   مشاهدها: {dict(scen)}")
print(f"صور بنسخة التدريب وما بالكاملة: {len(only_train)}")
print(f"هويات ناقصة بالكامل: {len(missing_ids)}   هويات ناقصة جزئياً: {len(partial_ids)}")
print("الهويات الناقصة:", " ".join(missing_ids))
same_train = sum(sha256(os.path.join(TRAIN_COPY, "image_train", f)) ==
                 sha256(os.path.join(FULL_COPY, "image_train", f)) for f in sorted(a & b))
print(f"الصور المشتركة المتطابقة بالـ hash: {same_train} من {len(a & b)}")
report["train"] = {"n_train_copy": len(a), "n_full": len(b),
                   "missing_images": only_full, "extra_images_in_train_copy": only_train,
                   "missing_images_by_scene": dict(scen),
                   "missing_ids": missing_ids, "partially_missing_ids": partial_ids,
                   "shared_identical_by_hash": same_train, "shared": len(a & b)}

# ── query / gallery ──
for split in ["image_query", "image_test"]:
    x, y = listing(TRAIN_COPY, split), listing(FULL_COPY, split)
    same_names = x == y
    same_hash = same_names and all(
        sha256(os.path.join(TRAIN_COPY, split, f)) == sha256(os.path.join(FULL_COPY, split, f)) for f in x)
    print(f"{split}: {len(x)} مقابل {len(y)}   نفس الأسماء={same_names}   نفس المحتوى (hash)={same_hash}")
    report[split] = {"n_train_copy": len(x), "n_full": len(y),
                     "same_names": same_names, "identical_by_hash": same_hash}

json.dump(report, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("✅ انحفظ:", OUT)
