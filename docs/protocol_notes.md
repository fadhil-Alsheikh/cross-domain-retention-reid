# Protocol notes

## Table 4, in-domain cumulative ablation
Components are added one at a time to the baseline and each step is evaluated in-domain
(384×192 for vehicles, 256×128 for persons, 20 epochs; re-ranking k1 = 25, k2 = 9, λ = 0.25).
The original `run_ablation.py` was run from a folder that no longer exists. Its results are in
`results/table4_ablation/*.json`, and its full console logs are kept by the authors.

## Table 6, isolated components
Each component is added alone to the same baseline (CosFace only) and trained from scratch:
20 epochs at 448×224, the same optimizer, schedule, augmentation and seeded sampler.
Post-processing (AQE + re-ranking) is evaluated on the baseline weights, with and without each step.
Seeds 42, 43 and 44 are paired: within a seed, every configuration starts from the same random state.

## Superseded scripts
`code/revision/aggregate_seeds.py` and `code/revision/run_retention_seed.py` are earlier versions kept for the record.
The reported seed results use `run_table6_seeds.py` and `aggregate_table6_seeds.py`.
