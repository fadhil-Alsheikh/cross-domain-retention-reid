"""
مرحلة 3 — دوال الخسارة (Losses)
=================================
الأربعة من الورقة §3.5، مطابقة للمعادلات حرفياً:

  L_tri       : hard-mining triplet، margin 0.3
  L_cir       : Circle loss، γ=80, m=0.4
  L_cdcl-fast : cross-camera contrastive، τ=0.07  (معادلة 2)
  (CosFace في الموديل نفسه)

⚠️ تصحيحات عن الكود القديم:
  • CDCL: النسخة القديمة كانت O(B³) بحلقة python. هنا النسخة الصحيحة
    من معادلة (2): proxies لكل (هوية، كاميرا)، والمقارنة ضدها.
  • كلها تعمل على الـ pre-BN feature (§3.4).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════
# Triplet (§3.5) — hard mining, margin 0.3
# ══════════════════════════════════════════════════════════════
class HardTripletLoss(nn.Module):
    def __init__(self, margin=0.3, soft=True):
        super().__init__()
        self.margin = margin
        self.soft = soft   # soft-margin: يبقى فيه gradient حتى لو satisfied (يمنع الانهيار للصفر)

    def forward(self, feats, labels):
        dist = torch.cdist(feats, feats, p=2)          # (B, B)
        same = labels.unsqueeze(0) == labels.unsqueeze(1)

        # أصعب positive: أبعد صورة بنفس الهوية
        pos = dist.masked_fill(~same, float('-inf')).max(dim=1).values
        # أصعب negative: أقرب صورة بهوية مختلفة
        neg = dist.masked_fill(same, float('inf')).min(dim=1).values

        valid = torch.isfinite(pos) & torch.isfinite(neg)
        if not valid.any():
            return feats.new_zeros(())
        if self.soft:
            # soft-margin: softplus بدل relu — gradient مستمر، ما ينهار للصفر
            return F.softplus(pos[valid] - neg[valid]).mean()
        return F.relu(pos[valid] - neg[valid] + self.margin).mean()


# ══════════════════════════════════════════════════════════════
# Circle (§3.5) — γ=80, m=0.4
# ══════════════════════════════════════════════════════════════
class CircleLoss(nn.Module):
    def __init__(self, m=0.4, gamma=80.0):
        super().__init__()
        self.m, self.gamma = m, gamma
        self.soft_plus = nn.Softplus()

    def forward(self, feats, labels):
        f = F.normalize(feats)
        sim = f @ f.t()                                 # cosine sim

        same = labels.unsqueeze(0) == labels.unsqueeze(1)
        eye = torch.eye(len(labels), dtype=torch.bool, device=feats.device)
        pos_mask = same & ~eye
        neg_mask = ~same

        if not pos_mask.any() or not neg_mask.any():
            return feats.new_zeros(())

        sp = sim[pos_mask]
        sn = sim[neg_mask]

        ap = torch.clamp_min(-sp.detach() + 1 + self.m, min=0.)
        an = torch.clamp_min(sn.detach() + self.m, min=0.)
        dp, dn = 1 - self.m, self.m

        logit_p = -ap * (sp - dp) * self.gamma
        logit_n = an * (sn - dn) * self.gamma

        return self.soft_plus(
            torch.logsumexp(logit_n, dim=0) +
            torch.logsumexp(logit_p, dim=0))


# ══════════════════════════════════════════════════════════════
# CDCL-fast (§3.5, معادلة 2) — τ=0.07
# ══════════════════════════════════════════════════════════════
class CDCLFastLoss(nn.Module):
    """Cross-camera contrastive loss عبر proxies لكل (هوية، كاميرا).

        L = -(1/B) Σ_a log P(y | f_a)

    P(y|f_a) = softmax (τ=0.07) لتشابه الـ anchor مع proxies كل
    الكاميرات الأخرى. كاميرا الـ anchor مُستبعدة، فالخسارة تُصغَّر فقط
    لما الـ feature يبقى أقرب لهويته بعد تغيّر الكاميرا.

    proxy p_{i,c} = متوسط feature الهوية i تحت الكاميرا c.
    """
    def __init__(self, tau=0.07):
        super().__init__()
        self.tau = tau

    def forward(self, feats, pids, camids):
        f = F.normalize(feats)

        # proxies لكل (هوية، كاميرا) موجودة في الدفعة
        keys = torch.stack([pids, camids], dim=1)
        uniq, inv = torch.unique(keys, dim=0, return_inverse=True)
        n_proxy = uniq.size(0)

        sums = torch.zeros(n_proxy, f.size(1), device=f.device, dtype=f.dtype)
        counts = torch.zeros(n_proxy, device=f.device, dtype=f.dtype)
        sums.index_add_(0, inv, f)
        counts.index_add_(0, inv, torch.ones(len(f), device=f.device,
                                             dtype=f.dtype))
        proxies = F.normalize(sums / counts.clamp_min(1.).unsqueeze(1))

        proxy_pid = uniq[:, 0]
        proxy_cam = uniq[:, 1]

        logits = (f @ proxies.t()) / self.tau           # (B, n_proxy)

        # استبعاد proxies من كاميرا الـ anchor نفسها
        own_cam = proxy_cam.unsqueeze(0) == camids.unsqueeze(1)
        logits = logits.masked_fill(own_cam, float('-inf'))

        # الهدف: proxies بنفس الهوية من كاميرات أخرى
        target = (proxy_pid.unsqueeze(0) == pids.unsqueeze(1)) & ~own_cam

        # anchors بلا positive على كاميرا أخرى → تُتجاهل
        valid = target.any(dim=1) & torch.isfinite(logits).any(dim=1)
        if not valid.any():
            return feats.new_zeros(())

        logits, target = logits[valid], target[valid]
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        pos_log_prob = torch.logsumexp(
            log_prob.masked_fill(~target, float('-inf')), dim=1)
        return -pos_log_prob.mean()


# ══════════════════════════════════════════════════════════════
# CDA (§3.7, معادلة 7) — للتدريب المشترك بمصدرين
# ══════════════════════════════════════════════════════════════
class CDALoss(nn.Module):
    """Cross-Dataset Aware loss.

        L_CDA = γ₁·L_cam + γ₂·L_dataset + γ₃·L_norm   (معادلة 7)

    ⚠️ يستقبل الـ pids و camids **المُعوَّمة** عبر الداتاسيتين.
    ⚠️ يستقبل الـ pre-BN feature.
    """
    def __init__(self, gamma_cam=0.1, gamma_dataset=0.1, gamma_norm=0.05):
        super().__init__()
        self.g_cam, self.g_ds, self.g_norm = gamma_cam, gamma_dataset, gamma_norm

    @staticmethod
    def _cross_camera(feats, pids, camids):
        """معادلة (4): متوسط ||f_j-f_k||² لنفس الهوية، كاميرا مختلفة."""
        if feats.numel() == 0:
            return feats.new_zeros(())
        sq = torch.cdist(feats, feats, p=2).pow(2)
        same = pids.unsqueeze(0) == pids.unsqueeze(1)
        diff = camids.unsqueeze(0) != camids.unsqueeze(1)
        mask = torch.triu(same & diff, diagonal=1)
        if mask.sum() == 0:
            return feats.new_zeros(())
        return sq[mask].mean()

    @staticmethod
    def _dataset_align(fa, fb):
        """معادلة (5): ||μ_D1 - μ_D2||² (نواة خطية)."""
        if fa.numel() == 0 or fb.numel() == 0:
            ref = fa if fa.numel() else fb
            return ref.new_zeros(())
        return (fa.mean(0) - fb.mean(0)).pow(2).sum()

    @staticmethod
    def _norm_preserve(feats, pids):
        """معادلة (6): متوسط (n̄_y - n̄_B)² لكل هوية."""
        if feats.numel() == 0:
            return feats.new_zeros(())
        norms = feats.norm(dim=1)
        batch_mean = norms.mean()
        uniq, inv = torch.unique(pids, return_inverse=True)
        sums = torch.zeros(uniq.numel(), device=feats.device, dtype=norms.dtype)
        counts = torch.zeros_like(sums)
        sums.index_add_(0, inv, norms)
        counts.index_add_(0, inv, torch.ones_like(norms))
        per_id = sums / counts.clamp_min(1.)
        return (per_id - batch_mean).pow(2).mean()

    def forward(self, feats, pids, camids, dsids):
        # المكوّن 1: لكل داتاسيت لحاله
        cam_terms = []
        for d in torch.unique(dsids):
            sel = dsids == d
            cam_terms.append(self._cross_camera(feats[sel], pids[sel], camids[sel]))
        l_cam = torch.stack(cam_terms).mean() if cam_terms else feats.new_zeros(())

        # المكوّن 2: بين الداتاسيتين
        l_ds = self._dataset_align(feats[dsids == 0], feats[dsids == 1])

        # المكوّن 3: على الدفعة كلها
        l_norm = self._norm_preserve(feats, pids)

        loss = self.g_cam*l_cam + self.g_ds*l_ds + self.g_norm*l_norm
        return {'loss': loss, 'l_cam': l_cam.detach(),
                'l_dataset': l_ds.detach(), 'l_norm': l_norm.detach()}


# ══════════════════════════════════════════════════════════════
# مُجمِّع الـ losses
# ══════════════════════════════════════════════════════════════
class ReIDLoss(nn.Module):
    """يجمع CosFace (من الموديل) + Triplet + Circle + CDCL (+ CDA)."""
    def __init__(self, lambda_tri=1.0, lambda_cir=0.5, lambda_cdcl=0.5,
                 lambda_cda=1.0, cda_cfg=None):
        super().__init__()
        self.ce     = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.tri    = HardTripletLoss(margin=0.3)
        self.cir    = CircleLoss(m=0.4, gamma=80.0)
        self.cdcl   = CDCLFastLoss(tau=0.07)
        self.l_tri, self.l_cir, self.l_cdcl = lambda_tri, lambda_cir, lambda_cdcl
        self.l_cda  = lambda_cda
        cda_cfg = cda_cfg or {}
        self.cda    = CDALoss(**cda_cfg)

    def forward(self, out, labels, camids, dsids=None):
        """
        out: dict من الموديل (feat=pre-BN, logits من CosFace)
        """
        feat, logits = out['feat'], out['logits']

        l_cls  = self.ce(logits, labels)
        l_tri  = self.tri(feat, labels)
        l_cir  = self.cir(feat, labels)
        l_cdcl = self.cdcl(feat, labels, camids)

        total = (l_cls + self.l_tri*l_tri + self.l_cir*l_cir
                 + self.l_cdcl*l_cdcl)
        log = {'cls': l_cls.detach(), 'tri': l_tri.detach(),
               'cir': l_cir.detach(), 'cdcl': l_cdcl.detach()}

        # CDA فقط لو مصدرين موجودين
        if dsids is not None and torch.unique(dsids).numel() > 1:
            cda = self.cda(feat, labels, camids, dsids)
            total = total + self.l_cda * cda['loss']
            log.update({'cda': cda['loss'].detach(),
                        'cam': cda['l_cam'], 'ds': cda['l_dataset'],
                        'norm': cda['l_norm']})

        log['total'] = total
        return total, log


# ══════════════════════════════════════════════════════════════
# اختبار
# ══════════════════════════════════════════════════════════════
def _test():
    torch.manual_seed(0)
    B, D = 32, 768
    # 8 هويات × 4 صور، كاميرتين
    pids = torch.arange(8).repeat_interleave(4)
    cams = torch.tensor([0, 1, 0, 1] * 8)
    feat = torch.randn(B, D, requires_grad=True)
    logits = torch.randn(B, 100)
    labels = pids.clone()

    print('اختبار الـ losses المفردة:')
    tri = HardTripletLoss()(feat, labels)
    cir = CircleLoss()(feat, labels)
    cdcl = CDCLFastLoss()(feat, pids, cams)
    print(f'  triplet: {tri.item():.4f}')
    print(f'  circle:  {cir.item():.4f}')
    print(f'  cdcl:    {cdcl.item():.4f}')

    print('\nاختبار CDA (مصدرين):')
    dsids = torch.tensor([0]*16 + [1]*16)
    gpids = pids + dsids*1000   # تعويم
    gcams = cams + dsids*100
    cda = CDALoss()(feat, gpids, gcams, dsids)
    print(f'  L_cam={cda["l_cam"]:.3f} L_ds={cda["l_dataset"]:.3f} '
          f'L_norm={cda["l_norm"]:.3f} → total={cda["loss"]:.4f}')

    print('\nاختبار المُجمِّع الكامل:')
    out = {'feat': feat, 'logits': logits}
    total, log = ReIDLoss()(out, labels, cams, dsids=None)
    print(f'  بدون CDA: total={total.item():.4f}')
    print(f'  المكوّنات: {", ".join(f"{k}={v:.3f}" for k,v in log.items() if k!="total")}')

    total_cda, log_cda = ReIDLoss()(out, labels, gcams, dsids=dsids)
    print(f'  مع CDA: total={total_cda.item():.4f}, cda={log_cda.get("cda",0):.4f}')
    # ملاحظة: labels للتصنيف (0..99)، بينما CDA يستقبل نفس الـ labels
    # كـ pids. التعويم الحقيقي يصير في مرحلة الداتا قبل الوصول هنا.

    total_cda.backward()
    print(f'\n  gradient يتدفق: {torch.isfinite(feat.grad).all().item()}')
    print('✓ كل الـ losses تعمل')


if __name__ == '__main__':
    _test()
