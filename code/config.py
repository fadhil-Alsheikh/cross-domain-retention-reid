"""
config.py — تهيئة مشتركة تكتشف البيئة تلقائياً
================================================
ملف واحد يشتغل على Kaggle و 4060 والحاسوب المحلي.
يكتشف البيئة ويضبط المسارات + إعدادات الذاكرة تلقائياً.

الاستخدام في أي مرحلة:
    from config import CFG
    print(CFG.veri_root, CFG.batch_size, CFG.device)
"""

import os
import torch


def _detect_env():
    """يكتشف: kaggle / local."""
    if os.path.exists('/kaggle'):
        return 'kaggle'
    return 'local'


class Config:
    def __init__(self):
        self.env = _detect_env()
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')

        # ── الذاكرة والدفعات حسب الـ GPU ──────────────────────
        gpu_gb = 0
        if torch.cuda.is_available():
            gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        self.gpu_gb = gpu_gb

        # BF16 متاح على Ampere+ (RTX 30xx/40xx، A100). T4 لا يدعمه.
        self.use_bf16 = (torch.cuda.is_available() and
                         torch.cuda.get_device_capability(0)[0] >= 8)
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float16

        # على 8GB (4060): batch صغير + accumulation + checkpointing
        # على أكبر (Kaggle T4 16GB / A100): batch أكبر
        if gpu_gb > 0 and gpu_gb < 12:
            # 4060 أو أي 8GB
            self.batch_p = 4          # هويات لكل دفعة
            self.batch_k = 4          # صور لكل هوية
            self.accum_steps = 6      # batch فعّال = 4*4*6 = 96
            self.grad_checkpoint = True
        elif gpu_gb < 20:
            # Kaggle T4 (~16GB)
            self.batch_p = 8
            self.batch_k = 4
            self.accum_steps = 3      # فعّال = 8*4*3 = 96
            self.grad_checkpoint = True
        else:
            # A100 أو أكبر
            self.batch_p = 24
            self.batch_k = 4
            self.accum_steps = 1      # فعّال = 96 مباشرة
            self.grad_checkpoint = False

        self.batch_size = self.batch_p * self.batch_k

        # ── المسارات حسب البيئة ────────────────────────────────
        if self.env == 'kaggle':
            base = '/kaggle/input'
            self.veri_root     = f'{base}/veri776/VeRi'          # عدّل لاسم datasetك
            self.cityflow_root = f'{base}/cityflow-reid-v2'      # عدّل
            self.market_root   = f'{base}/market1501/Market-1501-v15.09.15'
            self.output_dir    = '/kaggle/working/checkpoints'
        else:
            base = r'C:/1paper'
            self.veri_root     = rf'{base}/VeRi'
            self.cityflow_root = rf'{base}/cityflow_reid_v3'
            self.market_root   = rf'{base}/Market-1501/Market-1501-v15.09.15'
            self.output_dir    = rf'{base}/checkpoints'

        os.makedirs(self.output_dir, exist_ok=True)

        # ── إعدادات التدريب (من §4.1 بالورقة) ──────────────────
        self.epochs        = 120
        self.lr_backbone   = 4e-5
        self.lr_head       = 4e-4
        self.weight_decay  = 0.05
        self.warmup_epochs = 4     # كان 10 — قصير أنسب للتدريب 30-45 epoch
        self.feat_dropout  = 0.2   # dropout قبل BNNeck (تنظيم — يقلّل overfitting)
        self.num_workers   = 0 if os.name == 'nt' else 4   # Windows: 0

        # ── أوزان الـ losses (§3.5, §3.7) ──────────────────────
        self.lambda_tri  = 1.5
        self.lambda_cir  = 0.5
        self.lambda_cdcl = 0.5
        self.lambda_cda  = 1.0
        self.cda_gamma_cam     = 0.1
        self.cda_gamma_dataset = 0.1
        self.cda_gamma_norm    = 0.05

    def summary(self):
        print('='*55)
        print(f'البيئة    : {self.env}')
        print(f'الجهاز    : {self.device} ({self.gpu_gb:.1f} GB)')
        print(f'الدقة     : {"BF16" if self.use_bf16 else "FP16"}')
        print(f'batch     : {self.batch_p}×{self.batch_k}={self.batch_size}'
              f' × accum {self.accum_steps} = {self.batch_size*self.accum_steps} فعّال')
        print(f'checkpoint: {self.grad_checkpoint}')
        print(f'workers   : {self.num_workers}')
        print(f'VeRi      : {self.veri_root}')
        print(f'CityFlow  : {self.cityflow_root}')
        print(f'Market    : {self.market_root}')
        print(f'output    : {self.output_dir}')
        print('='*55)


CFG = Config()


if __name__ == '__main__':
    CFG.summary()
