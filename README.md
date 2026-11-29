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
| `code/revision/` | Scripts added during review: Table 6 over seeds, bootstrap, Market-1501 official protocol, Market-1501 → MSMT17, CDA term ablations and seeds, VehicleID evaluation, gallery-size sensitivity, VeRi/GeM checks, CityFlow manifests |
| `code/kaggle/` | Single-cell Kaggle versions of the evaluation-only analyses (T4, FP16) |
| `code/figures/` | Scripts that draw Figures 1 and 2 |
| `data_manifests/cityflow/` | CityFlow extraction settings, manifests of the full extraction (533 training identities) and of the training copy (490 identities), with SHA-256 for every image |
| `results/` | JSON results behind Tables 4 to 8 and the gallery-size analysis, with per-query AP arrays |
| `docs/` | Identity and camera namespaces, code versions, protocol notes |

## Environment

Python 3.11, PyTorch with CUDA, `timm` (ViT-B/16 weights `vit_base_patch16_224.augreg2_in21k_ft_in1k`), NumPy. See `requirements.txt`.
All training runs used one RTX 4060 (8 GB) with bfloat16 mixed precision and gradient checkpointing.
Edit the dataset roots in `code/config.py` (`base = ...`) before running.

## Datasets

Images are **not** redistributed. Obtain them from the official sources:
VeRi-776, Market-1501, MSMT17, the CityFlow multi-camera tracking data (AI City Challenge, scenes S01-S05) and PKU VehicleID (released by the National Engineering Laboratory for Video Technology, Peking University, under its licence agreement).

### VeRi-776 training set

The published VeRi-776 statistics (37,778 training images, 576 identities) are the reference counts of the benchmark.
The loader keeps only training images that have an entry in the official label file `train_label.xml`.
In the copy used here, `image_train` holds 37,777 images and 32 of them have no entry in that file.
All 24 images of identity 0389 are among these 32, so this identity is not part of the training set.
The loader therefore uses 37,745 labelled images of 575 identities. Query (1,678) and gallery (11,579) are the official sets.
`code/revision/verify_veri_gem.py` reproduces these counts and also reports the learned GeM exponent p of every checkpoint.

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
| Table 5 and CDA term ablations | `python code/revision/train_cda_ablation.py --tag cda_full --seed 42 --veri-root ... --cityflow-root ... --out ...`; same with `--tag nocda --no-cda`; `--tag cda_noCam --gamma-cam 0`; `--tag cda_noDS --gamma-ds 0`; `--tag cda_noNorm --gamma-norm 0`. `nocda`, `cda_full` and `cda_noCam` are repeated with `--seed 43` and `--seed 44` (tags `nocda_s43`, `cda_full_s43`, ...); `cda_noDS` and `cda_noNorm` use seed 42 only. Then `python code/revision/summarize_cda.py --dir ...` | `results/cda_ablation/joint_{tag}.json` |
| Table 6, retention over seeds | `python code/revision/run_table6_seeds.py --source veri --target cityflow --seed 43 --veri-root ... --cityflow-root ... --out ...` (repeat for both directions and seeds 42-44; seed 42 with `--eval-only --legacy-dir`) then `python code/revision/aggregate_table6_seeds.py --dir ...` | `results/table6_seeds/` |
| Table 7, VehicleID as an unseen target | `python code/revision/eval_vehicleid.py ...` (evaluation only; Test-800 and Test-2400, one gallery image per identity, 10 random draws). Part A: the Table 6 retention models, seeds 42-44. Part B: the joint CDA models of Table 5, all seeds; `--joint-only` runs Part B alone | `results/vehicleid/` (`vehicleid_summary.json`, `vehicleid_joint.json` with a 3-seed summary) |
| Table 8, Market-1501 → MSMT17 | `code/kaggle/kaggle_table7_market_msmt17.py` (local: `code/revision/run_market_to_msmt17.py`) | `retention_market_to_msmt17.json` |
| Gallery-size sensitivity | `python code/revision/eval_gallery_sensitivity.py --veri-root ... --cityflow-root ... --legacy-dir ... --out ...` | `results/gallery_sensitivity/gallery_sensitivity.json` |
| Figure 1 | `python code/figures/make_fig1_print.py Figure1.pptx` | |
| Figure 2 | `python code/figures/fig2_retention_alpha0.py` | |

## Protocol details that change numbers

* **Unseen target cameras.** Every model is evaluated on the target with the camera embedding switched off (`cam_scale = 0`, i.e. α_cam = 0) and the scene embedding disabled.
* **Re-ranking settings.** Retention protocol: k1 = 20, k2 = 6, λ = 0.3 (passed explicitly). Final models and in-domain ablation: k1 = 25, k2 = 9, λ = 0.25 (defaults of `code/evaluate.py`). AQE: k = 5, α = 2.
* **Batch.** Physical batch 16 (4 identities × 4 images), 6 accumulation steps. Every loss and the BatchNorm statistics see 16 images; the batch of 96 applies to the parameter update only.
* **Bootstrap.** Paired over test queries, B = 1000, source and target resampled independently. R is reported only when |Δin| ≥ 3σ and |Δin| ≥ 0.1 mAP. Intervals describe test-query sampling, not training variability; training variability is given by the seeds.
* **Seeds.** Table 6, Table 7 (Part A) and Table 8 use seeds 42-44. In Table 5 and Table 7 (Part B), `nocda`, `cda_full` and `cda_noCam` use seeds 42-44 and are reported as mean ± SD across seeds; `cda_noDS` and `cda_noNorm` use seed 42 only.
* **Market-1501.** Official protocol: junk images (identity −1) are removed from the gallery (`eval_market_official.py`).
* **VehicleID.** Used for evaluation only; no model is trained on it.

## Pretrained weights

Trained checkpoints are archived on Zenodo: [https://doi.org/10.5281/zenodo.24303073](https://doi.org/10.5281/zenodo.24303073). The archive holds the seed-42 models; models of seeds 43 and 44 can be retrained with the commands above.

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
