"""
مرحلة 2 — الموديل (ViT + BNNeck + CosFace + H-SIE)
====================================================
مطابق لـ §3.2–3.4 من الورقة، بدون DIGA.

المعمارية:
  ViT (L/16 أو B/16) → [class token ⊕ GeM(patches)] → دمج linear-BN-GELU
  → H-SIE (camera + scene) → BNNeck → CosFace

قرارات من الورقة (حرفياً):
  • GeM بأس p قابل للتعلم، init 3.0                    (§3.2)
  • الدمج: concat(cls, gem) → Linear-BN-GELU → 1024     (§3.2)
  • α_cam قابل للتعلم init 0.1 (مو 3.0)                  (§3.3)
  • α_scene لـ CityFlow، init 0.1                        (§3.3)
  • pre-BN للـ triplet/circle، post-BN للتصنيف/الاسترجاع (§3.4)
  • CosFace m=0.35, s=64                                 (§3.4)

للـ 4060 (8GB): يدعم gradient checkpointing لتقليل الذاكرة.
نطوّر على vit_base، نبلّغ على vit_large (نفس الكود).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ══════════════════════════════════════════════════════════════
# GeM Pooling (§3.2)
# ══════════════════════════════════════════════════════════════
class GeM(nn.Module):
    """Generalized Mean pooling، الأس p قابل للتعلم (init 3.0)."""
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        # x: (B, N, D) — تجميع عبر الـ patches (البُعد N)
        return x.clamp(min=self.eps).pow(self.p).mean(dim=1).pow(1.0 / self.p)


# ══════════════════════════════════════════════════════════════
# Hierarchical SIE (§3.3)
# ══════════════════════════════════════════════════════════════
class HierarchicalSIE(nn.Module):
    """camera embedding + (اختياري) scene embedding.

    α قابل للتعلم يبدأ 0.1 (بدل 3.0 الثابت في TransReID).
    scene يُفعّل فقط لو n_scenes > 0 (CityFlow).
    """
    def __init__(self, dim, n_cameras, n_scenes=0, init_scale=0.1):
        super().__init__()
        self.E_cam = nn.Embedding(n_cameras, dim)
        nn.init.normal_(self.E_cam.weight, std=0.02)
        self.alpha_cam = nn.Parameter(torch.full((1,), init_scale))

        self.use_scene = n_scenes > 0
        if self.use_scene:
            self.E_scene = nn.Embedding(n_scenes, dim)
            nn.init.normal_(self.E_scene.weight, std=0.02)
            self.alpha_scene = nn.Parameter(torch.full((1,), init_scale))

    def forward(self, feat, cam_ids, scene_ids=None, cam_scale=None):
        """
        cam_scale: لو مُعطى، يستبدل alpha_cam (للتقييم بـ α_cam=0
                   على كاميرات غير مرئية — §4.7.2).
        """
        a_cam = self.alpha_cam if cam_scale is None else cam_scale
        # نضمن cam_ids ضمن النطاق (للـ ablation: num_cameras=1 → كل الكاميرات تُطوى لصفر)
        cam_ids = cam_ids.clamp(max=self.E_cam.num_embeddings - 1)
        out = feat + a_cam * self.E_cam(cam_ids)
        if self.use_scene and scene_ids is not None:
            scene_ids = scene_ids.clamp(max=self.E_scene.num_embeddings - 1)
            out = out + self.alpha_scene * self.E_scene(scene_ids)
        return out


# ══════════════════════════════════════════════════════════════
# CosFace classifier (§3.4)
# ══════════════════════════════════════════════════════════════
class CosFace(nn.Module):
    """CosFace: margin m=0.35, scale s=64 (الورقة)."""
    def __init__(self, dim, n_classes, m=0.35, s=64.0):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_classes, dim))
        nn.init.xavier_uniform_(self.W)
        self.m, self.s = m, s

    def forward(self, x, labels=None):
        cos = F.linear(F.normalize(x), F.normalize(self.W))
        if labels is None:
            return cos * self.s              # للاستدلال
        onehot = torch.zeros_like(cos)
        onehot.scatter_(1, labels.view(-1, 1), 1.0)
        return self.s * (cos - onehot * self.m)


# ══════════════════════════════════════════════════════════════
# الموديل الكامل
# ══════════════════════════════════════════════════════════════
class ReIDModel(nn.Module):
    """ViT + dual-token/GeM pooling + H-SIE + BNNeck + CosFace.

    Args:
        num_classes: عدد هويات التدريب
        num_cameras: عدد الكاميرات (بعد التعويم في الوضع المشترك)
        num_scenes:  0 لغير CityFlow
        backbone:    'vit_base_patch16_224' أو 'vit_large_patch16_224'
        img_size:    (384,192) مركبات / (256,128) أشخاص
        grad_checkpoint: True لتوفير الذاكرة على 4060
    """
    def __init__(self, num_classes, num_cameras, num_scenes=0,
                 backbone='vit_base_patch16_224',
                 img_size=(384, 192), pretrained=True,
                 grad_checkpoint=True, feat_dropout=0.0):
        super().__init__()

        self.vit = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0,
            global_pool='', img_size=img_size, dynamic_img_size=True,
        )
        self.feat_dim = self.vit.embed_dim   # 768 (B) أو 1024 (L)

        if grad_checkpoint:
            # يقلّل ذاكرة الـ activations بشكل كبير — مهم على 8GB
            self.vit.set_grad_checkpointing(True)

        # GeM + دمج (§3.2)
        self.gem = GeM(p=3.0)
        self.fusion = nn.Sequential(
            nn.Linear(2 * self.feat_dim, self.feat_dim),
            nn.BatchNorm1d(self.feat_dim),
            nn.GELU(),
        )

        # H-SIE (§3.3)
        self.sie = HierarchicalSIE(self.feat_dim, num_cameras, num_scenes)

        # BNNeck (§3.4) — bias مُعطّل حسب BoT
        self.dropout = nn.Dropout(feat_dropout) if feat_dropout > 0 else nn.Identity()
        self.bnneck = nn.BatchNorm1d(self.feat_dim)
        self.bnneck.bias.requires_grad_(False)

        # CosFace (§3.4)
        self.classifier = CosFace(self.feat_dim, num_classes)

    def forward_features(self, imgs, cam_ids, scene_ids=None,
                         cam_scale=None):
        """يرجّع الـ pre-BN feature (للـ metric losses والـ CDA)."""
        tokens = self.vit.forward_features(imgs)   # (B, 1+N, D)
        cls = tokens[:, 0]                          # class token
        patches = tokens[:, 1:]                     # patch tokens
        gem = self.gem(patches)                     # (B, D)
        feat = self.fusion(torch.cat([cls, gem], dim=1))   # (B, D)
        feat = self.sie(feat, cam_ids, scene_ids, cam_scale)
        return feat

    def forward(self, imgs, cam_ids, labels=None, scene_ids=None,
                cam_scale=None):
        """
        Returns:
            dict: feat (pre-BN), feat_bn (post-BN), logits
        """
        feat = self.forward_features(imgs, cam_ids, scene_ids, cam_scale)
        feat_bn = self.bnneck(self.dropout(feat))
        logits = self.classifier(feat_bn, labels)
        return {'feat': feat, 'feat_bn': feat_bn, 'logits': logits}

    @torch.no_grad()
    def extract(self, imgs, cam_ids, scene_ids=None, cam_scale=None):
        """للتقييم: يرجّع الـ post-BN L2-normalized feature."""
        feat = self.forward_features(imgs, cam_ids, scene_ids, cam_scale)
        feat_bn = self.bnneck(feat)
        return F.normalize(feat_bn)


# ══════════════════════════════════════════════════════════════
# اختبار سريع
# ══════════════════════════════════════════════════════════════
def _test():
    print('اختبار الموديل...')
    for backbone, dim in [('vit_base_patch16_224', 768)]:
        # نبني بدون pretrained للاختبار السريع (ما ننزّل أوزان)
        model = ReIDModel(
            num_classes=100, num_cameras=20, num_scenes=6,
            backbone=backbone, img_size=(384, 192),
            pretrained=False, grad_checkpoint=True,
        )
        model.train()

        B = 4
        imgs = torch.randn(B, 3, 384, 192)
        cams = torch.randint(0, 20, (B,))
        scenes = torch.randint(0, 6, (B,))
        labels = torch.randint(0, 100, (B,))

        out = model(imgs, cams, labels=labels, scene_ids=scenes)
        print(f'\n[{backbone}] feat_dim={model.feat_dim}')
        print(f'  feat (pre-BN):  {tuple(out["feat"].shape)}')
        print(f'  feat_bn:        {tuple(out["feat_bn"].shape)}')
        print(f'  logits:         {tuple(out["logits"].shape)}')

        # تأكد الـ gradient يتدفق
        loss = out['logits'].sum() + out['feat'].sum()
        loss.backward()
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in model.parameters() if p.requires_grad)
        print(f'  gradient يتدفق: {has_grad}')

        # تأكد α_cam و α_scene يبدأون 0.1
        print(f'  α_cam init:   {model.sie.alpha_cam.item():.2f} (متوقع 0.10)')
        print(f'  α_scene init: {model.sie.alpha_scene.item():.2f} (متوقع 0.10)')

        # اختبار cam_scale=0 (للتقييم على كاميرات غير مرئية §4.7.2)
        model.eval()
        feat_eval = model.extract(imgs, cams, scenes, cam_scale=0.0)
        print(f'  extract (α_cam=0): {tuple(feat_eval.shape)}, '
              f'L2-norm={feat_eval.norm(dim=1).mean().item():.3f} (متوقع 1.0)')

        # عدّ المعاملات
        n_train = sum(p.numel() for p in model.parameters()
                      if p.requires_grad)
        print(f'  معاملات قابلة للتدريب: {n_train/1e6:.1f}M')

    print('\n✓ الموديل يعمل')


if __name__ == '__main__':
    _test()
