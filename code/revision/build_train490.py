# build_train490.py — يعيد بناء نسخة تدريب CityFlow (490 هوية) من الاستخراج الكامل
# نسخة التدريب = الاستخراج الكامل مقطوع بترتيب أسماء الملفات، آخر ملف بيها:
#   000489_s05_033_002660.jpg
import os, sys, shutil

FULL = r"D:\1paper\cityflow_reid_v3\cityflow_reid_v3"   # الاستخراج الكامل (533 هوية)
DST  = r"D:\1paper\cityflow_reid_train490"              # النسخة الجديدة (490 هوية)
LAST_TRAIN_FILE = "000489_s05_033_002660.jpg"

for split in ["image_train", "image_query", "image_test"]:
    src_dir, dst_dir = os.path.join(FULL, split), os.path.join(DST, split)
    os.makedirs(dst_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith((".jpg", ".png")))
    if split == "image_train":
        files = files[: files.index(LAST_TRAIN_FILE) + 1]      # القطع بنفس مكان نسخة التدريب
    for f in files:
        d = os.path.join(dst_dir, f)
        if not os.path.exists(d):
            shutil.copy2(os.path.join(src_dir, f), d)
    ids = {f.split("_")[0] for f in files}
    print(f"{split}: {len(files)} صورة، {len(ids)} هوية")

n = len(os.listdir(os.path.join(DST, "image_train")))
if n != 16217:
    sys.exit(f"❌ image_train فيه {n} صورة، المطلوب 16217")
print(f"✅ النسخة جاهزة: {DST}")
