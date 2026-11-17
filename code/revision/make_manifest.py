# make_manifest_490.py — manifest لنسخة تدريب CityFlow (مع SHA-256 لكل صورة)
import os, json, hashlib, collections

ROOT = r"C:\1paper\cityflow_reid_v3"   # عدّل المسار إذا لكيتها بمكان ثاني
OUT  = os.path.join(ROOT, "training_copy_manifest.json")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

result = {"root": ROOT, "splits": {}}
for split in ["image_train", "image_query", "image_test"]:
    d = os.path.join(ROOT, split)
    files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".png")))
    ids   = sorted({f.split("_")[0] for f in files})
    cams  = sorted({int(f.split("_")[2]) for f in files})
    scen  = collections.Counter(f.split("_")[1] for f in files)
    print(f"{split}: {len(files)} صورة، {len(ids)} هوية، {len(cams)} كاميرا، scenes={dict(scen)}")
    result["splits"][split] = {
        "n_images": len(files), "n_ids": len(ids), "ids": ids,
        "files": [{"name": f, "sha256": sha256(os.path.join(d, f))} for f in files],
    }

json.dump(result, open(OUT, "w", encoding="utf-8"), indent=1)
print("✅ انحفظ:", OUT)
