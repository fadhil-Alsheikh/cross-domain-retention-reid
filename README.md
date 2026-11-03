# Measuring Cross-Domain Transferability in Person and Vehicle Re-Identification

Code, data manifests and results for the paper

> F. K. Al-Sheikh and I. H. Ali, "Measuring Cross-Domain Transferability in Person and Vehicle Re-Identification: A Retention Metric and Cross-Dataset Analysis", *International Journal of Intelligent Engineering and Systems* (under review, Paper ID 20267208).

The paper measures how much of a component's in-domain gain survives a change of camera network, with the retention ratio

    R = Δcross / Δin

where both deltas are paired differences between the same baseline trained with and without one component.

## Repository layout

| Folder | Content |
|---|---|
| `code/` | Shared library used by every experiment: `config.py`, `datasets.py`, `reid_model.py`, `losses.py`, `train.py`, `evaluate.py`, `run_4060.py` |
| `code/revision/` | Scripts added during review: Table 6 over seeds, bootstrap, Market-1501 official protocol, Market-1501 → MSMT17, CDA term ablations, CityFlow manifests |
| `code/kaggle/` | Single-cell Kaggle versions of the evaluation-only analyses (T4, FP16) |
| `code/figures/` | Scripts that draw Figures 1 and 2 |
| `data_manifests/cityflow/` | CityFlow extraction settings, manifests of the full extraction (533 training identities) and of the training copy (490 identities), with SHA-256 for every image |
| `results/` | JSON results behind Tables 4 to 7 and per-query AP arrays |
| `docs/` | Identity and camera namespaces, code versions, protocol notes |

## Environment

Python 3.11, PyTorch with CUDA, `timm` (ViT-B/16 weights `vit_base_patch16_224.augreg2_in21k_ft_in1k`), NumPy. See `requirements.txt`.
All training runs used one RTX 4060 (8 GB) with bfloat16 mixed precision and gradient checkpointing.
Edit the dataset roots in `code/config.py` (`base = ...`) before running.

## Datasets

Images are **not** redistributed. Obtain them from the official sources:
VeRi-776, Market-1501, MSMT17 and the CityFlow multi-camera tracking data (AI City Challenge, scenes S01-S05).

### CityFlow re-identification split

The official CityFlow re-identification server is closed, so a split is derived from the tracking ground truth
(every 10th frame, boxes of at least 32 px, at most 20 crops per identity-camera pair, scenes S01-S05, 40 cameras,
identity-disjoint 80/20 split with seed 42). See `data_manifests/cityflow/extraction_manifest.json`.

| | images | identities |
|---|---|---|
| full extraction, train | 17,393 | 533 |
| training copy used in the paper, train | 16,217 | 490 |
| query (both copies, byte-identical) | 613 | 133 |
| gallery (both copies, byte-identical) | 4,264 | 133 |

The training copy is the full extraction truncated in sorted file order: it ends at
`000489_s05_033_002660.jpg`, so the last 43 identities (1,176 images, all scene S05) are absent.
One shared training image (`000388_s05_027_002310.jpg`) differs in content between the two copies.
`cityflow_copy_comparison.json` lists every difference.

Rebuild the exact training copy from the full extraction:

    python code/revision/build_train490.py      # edit FULL and DST at the top

## Reproducing the results

| Result | Command | Output |
|---|---|---|
| Final models (Tables 2, 3) | `python code/run_4060.py --dataset veri --epochs 30` (448×224); `--dataset cityflow --epochs 45` (384×192); `--dataset market --epochs 35` (256×128) | `{dataset}_BEST.pt` |
| Market-1501 official protocol | `python code/revision/eval_market_official.py` | `market_official_eval.json` |
| Table 4, in-domain ablation | see `docs/protocol_notes.md` (original `run_ablation.py` not recovered; full console logs are kept) | `results/table4_ablation/*.json` |
| Table 6, retention over seeds | `python code/revision/run_table6_seeds.py --source veri --target cityflow --seed 43 --veri-root ... --cityflow-root ... --out ...` (repeat for both directions and seeds 42-44; seed 42 with `--eval-only --legacy-dir`) then `python code/revision/aggregate_table6_seeds.py --dir ...` | `results/table6_seeds/` |
| Table 5 and CDA term ablations | `python code/revision/train_cda_sweep.py --tag cda_bal`; `--tag nocda_bal --no-cda`; `--tag cda_noCam --gamma-cam 0`; `--tag cda_noDS --gamma-ds 0`; `--tag cda_noNorm --gamma-norm 0`; then `summarize_cda.py` | `joint_{tag}.json` |
| Table 7, Market-1501 → MSMT17 | `code/kaggle/kaggle_table7_market_msmt17.py` (local: `code/revision/run_market_to_msmt17.py`) | `retention_market_to_msmt17.json` |
| Figure 1 | `python code/figures/make_fig1_print.py Figure1.pptx` | |
| Figure 2 | `python code/figures/fig2_retention_alpha0.py` | |

## Protocol details that change numbers

* **Unseen target cameras.** Every model is evaluated on the target with the camera embedding switched off (`cam_scale = 0`, i.e. α_cam = 0) and the scene embedding disabled.
* **Re-ranking settings.** Retention protocol: k1 = 20, k2 = 6, λ = 0.3 (passed explicitly). Final models and in-domain ablation: k1 = 25, k2 = 9, λ = 0.25 (defaults of `code/evaluate.py`). AQE: k = 5, α = 2.
* **Batch.** Physical batch 16 (4 identities × 4 images), 6 accumulation steps. Every loss and the BatchNorm statistics see 16 images; the batch of 96 applies to the parameter update only.
* **Bootstrap.** Paired over test queries, B = 1000, source and target resampled independently. R is reported only when |Δin| ≥ 3σ and |Δin| ≥ 0.1 mAP. Intervals describe test-query sampling, not training variability; training variability is given by the seeds.
* **Market-1501.** Official protocol: junk images (identity −1) are removed from the gallery (`eval_market_official.py`).

## Pretrained weights

Trained checkpoints are available at [Zenodo DOI].

## Citation

    @article{alsheikh2026retention,
      author  = {F. K. Al-Sheikh and I. H. Ali},
      title   = {Measuring Cross-Domain Transferability in Person and Vehicle Re-Identification: A Retention Metric and Cross-Dataset Analysis},
      journal = {International Journal of Intelligent Engineering and Systems},
      year    = {2026},
      note    = {under review}
    }

## Licence

Code: MIT (see `LICENSE`). Dataset images remain under their original licences.
