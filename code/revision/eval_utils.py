"""
eval_utils.py — أدوات تقييم مشتركة لسكربتات المراجعة (v6)
=========================================================
  • ap_per_query      : AP و hit@1 لكل query (نفس بروتوكول compute_map_cmc)
  • eval_chunked      : mAP/R1 لـ gallery كبير (MSMT17) بدون مصفوفة مسافات كاملة
  • extract_feats     : استخراج features بنفس طريقة run_retention (flip، بدون TTA)
  • paired_bootstrap  : فواصل ثقة لـ Δ و R بإعادة سحب الـ queries

بروتوكول الاستبعاد (مطابق لـ evaluate.compute_map_cmc):
  نتجاهل صور الـ gallery بنفس (pid AND camid) للـ query.
  اختياري junk_pids: هويات تُستبعد من الـ gallery كلياً (Market: pid=-1).
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

_M, _S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def ap_per_query(dist, q_pids, q_cams, g_pids, g_cams):
    """يرجّع (ap, hit1) لكل query؛ NaN للـ queries بلا مطابقة صالحة."""
    nq = dist.shape[0]
    idx = np.argsort(dist, axis=1)
    ap = np.full(nq, np.nan)
    hit1 = np.full(nq, np.nan)
    for i in range(nq):
        order = idx[i]
        keep = ~((g_pids[order] == q_pids[i]) & (g_cams[order] == q_cams[i]))
        m = (g_pids[order] == q_pids[i])[keep]
        if not m.any():
            continue
        hit1[i] = float(m[0])
        cs = m.cumsum()
        prec = cs / (np.arange(len(m)) + 1.0)
        ap[i] = (prec * m).sum() / m.sum()
    return ap, hit1


def eval_chunked(qf, q_pids, q_cams, gf, g_pids, g_cams, chunk=512):
    """نفس ap_per_query لكن على دفعات queries — للـ gallery الضخم (MSMT17)."""
    aps, hits = [], []
    for s in range(0, qf.size(0), chunk):
        d = torch.cdist(qf[s:s + chunk], gf, p=2).pow(2).numpy()
        a, h = ap_per_query(d, q_pids[s:s + chunk], q_cams[s:s + chunk],
                            g_pids, g_cams)
        aps.append(a); hits.append(h)
    return np.concatenate(aps), np.concatenate(hits)


@torch.no_grad()
def extract_feats(model, items, size, device, scene_map=None,
                  ignore_scene=False, num_workers=0, dataset_cls=None):
    """flip-TTA فقط (مثل run_retention._mean_ap)."""
    et = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(_M, _S)])
    ld = DataLoader(dataset_cls(items, et, scene_map=scene_map or {}),
                    batch_size=128, num_workers=num_workers)
    model.eval()
    fs, ps, cs = [], [], []
    for imgs, pid, cam, dsid, scene in ld:
        imgs, cam = imgs.to(device), cam.to(device)
        sc = None if ignore_scene else (scene.to(device) if scene.any() else None)
        f = model.extract(imgs, cam, sc)
        f2 = model.extract(torch.flip(imgs, dims=[3]), cam, sc)
        fs.append(F.normalize(f + f2).cpu()); ps.append(pid); cs.append(cam.cpu())
    return torch.cat(fs), torch.cat(ps).numpy(), torch.cat(cs).numpy()


def paired_bootstrap(ap_in_base, ap_in_comp, ap_x_base, ap_x_comp,
                     B=1000, seed=0):
    """Paired bootstrap على الـ queries (نفس العينة للنموذجين → فرق مزدوج).

    يعيد سحب queries المصدر وqueries الهدف بشكل مستقل، ويحسب لكل سحبة:
        Δ_in* = mean(AP_comp) - mean(AP_base)   على queries المصدر
        Δ_x*  = نفسه على queries الهدف
        R*    = Δ_x* / Δ_in*
    يقيس تباين مجموعة الاختبار فقط (مو تباين التدريب — ذاك تقيسه البذور).
    """
    rng = np.random.default_rng(seed)
    vi = ~np.isnan(ap_in_base) & ~np.isnan(ap_in_comp)
    vx = ~np.isnan(ap_x_base) & ~np.isnan(ap_x_comp)
    di = (ap_in_comp - ap_in_base)[vi] * 100
    dx = (ap_x_comp - ap_x_base)[vx] * 100
    bi = np.array([di[rng.integers(0, len(di), len(di))].mean() for _ in range(B)])
    bx = np.array([dx[rng.integers(0, len(dx), len(dx))].mean() for _ in range(B)])
    with np.errstate(divide='ignore', invalid='ignore'):
        br = bx / bi
    pct = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    d_in, d_x = float(di.mean()), float(dx.mean())
    sigma_in = float(bi.std(ddof=1))
    return {
        'delta_in': d_in, 'delta_in_sigma': sigma_in, 'delta_in_ci95': pct(bi),
        'delta_cross': d_x, 'delta_cross_sigma': float(bx.std(ddof=1)),
        'delta_cross_ci95': pct(bx),
        'R': (d_x / d_in) if abs(d_in) > 1e-9 else None,
        'R_ci95': pct(br),
        # شرط القبول بالورقة (§3.8): |Δ_in| ≥ 3σ
        'admitted_3sigma': bool(abs(d_in) >= 3 * sigma_in),
        'n_queries_in': int(vi.sum()), 'n_queries_cross': int(vx.sum()),
    }
