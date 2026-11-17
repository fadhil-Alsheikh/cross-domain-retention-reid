# Which code produced which result

`code/` holds the library as it ran on the training machine for the seed experiments (November 2026).
Compared with the copy archived when the paper was first written, it differs only in:

* `config.py`, `datasets.py`: dataset root paths.
* `reid_model.py`: camera and scene indices are clamped to the embedding table (needed when an isolated model has one camera slot).
* `train.py`: an optional warm-restart schedule; it is off (`restart_epoch = None`) in every reported run, so the schedule is the same single cosine cycle.

`code/evaluate.py` is the archived version whose re-ranking defaults (k1 = 25, k2 = 9, λ = 0.25) produced the final-model and in-domain ablation numbers. The training machine's copy had other defaults (15, 4, 0.3), which no reported number uses: the retention scripts pass k1 = 20, k2 = 6, λ = 0.3 explicitly.

`losses.py` is identical in both copies. The triplet loss is the soft-margin form, softplus(d_ap − d_an), on the hardest positive and negative of each anchor.

## Scripts not recovered
* `run_ablation.py` (Table 4) and the exact `train_cda.py` version behind the two Table 5 models were run from a folder that no longer exists. Their console logs are kept. Table 5 and the CDA term ablations are re-run with `code/revision/train_cda_sweep.py`.
