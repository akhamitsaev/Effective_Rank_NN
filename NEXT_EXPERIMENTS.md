# Remaining Effective Rank experiments (Windows / CUDA)

Run all commands from the repository root in branch
`feature/iterative-rank-compression`.
These experiments **do not overwrite** `runs/iterative` (completed ResNet-20
compression). They reuse local CIFAR-10 data and the original 45k/5k split.
The official test split remains untouched.

## A. Rank dynamics during training, ResNet-20

The original best checkpoint does not contain earlier activation ranks.
Therefore retrain the same ResNet-20 setup **once**, measuring activations at
fixed epochs 0, 1, 5, 10, 20, 30, 40 and 50:

```cmd
python rank_dynamics.py --device cuda --epochs 50 --batch-size 128 --workers 4
```

Outputs: `runs/rank_dynamics/rank_epochs.csv`, `rank_epochs_spatial.png`,
`rank_epochs_pooled.png`, `training_history.csv`.
Each measurement uses the **same 5000 validation images**.

## B. Test whether ResNet-20 layer ERank predicts compressibility

Prune **one** of the 9 internal convolution widths at a time by 25% or 50%.
Always select the retained filters with the same L1 rule. Measure validation
accuracy both before and after the same 5-epoch fine-tuning.
Compare the original ERank/width of a layer against the measured accuracy drop.

```cmd
python layer_sensitivity.py --device cuda --finetune-epochs 5
```

Outputs: `runs/layer_sensitivity/results.csv`,
`rank_predicts_layer_sensitivity.png`, `correlations.json`.
Spearman correlations are exploratory: 9 layers are a small sample, and
different layers also differ in parameter count and stage.

## C. Second architecture: ViT-Tiny / CIFAR-10

ViT-Tiny: **192 embedding dimensions, 12 blocks, 3 attention heads, FFN
width 768**, patches 4x4 (64 image tokens + CLS). We prune each block's FFN
hidden neurons (`fc1 -> GELU -> fc2`), *not* attention heads or the
residual embedding width. The analogy with ResNet is internal channel width.

```cmd
python run_vit.py --device cuda --epochs 50 --steps 5 --finetune-epochs 15 --scratch-steps 5 --batch-size 128 --workers 4
```

This performs:
1. Baseline ViT-Tiny training for 50 epochs, measuring Pooled/Spatial ERank at
   selected epochs (0, 1, 5, 10, 20, 30, 40, 50). Rank computations use a
   **fixed subset of 1000 validation images** (the accuracy evaluation uses all
   5000). Baseline ranks for compression are remeasured at the **best** checkpoint.
2. Five rank-guided iterations for **both** Spatial and Pooled. Each step
   uses the same half-gap rule as ResNet-20, remeasuring ranks after fine-tuning.
3. At each step, matched-parameter **Uniform / Random / L1** controls (they
   continue their own weights from their previous step).
4. **Scratch training at step 5** for each method, plus a separate rank-based
   **one-shot** control (fine-tuning and scratch) for each rank representation.
   This provides the key scratch-vs-finetune comparison without repeating
   scratch on every intermediate ViT step.
5. Validation accuracy, parameters, approximate FLOPs, batch-1 latency,
   compression trajectory and convergence data.

The main ViT experiment uses `--steps 5 --finetune-epochs 15 --scratch-steps 5`.
The run uses all five iterations; do not describe it as an eight-step convergence study.

Outputs in `runs/vit_tiny/`: `baseline/result.json`,
`baseline/rank_epochs.csv`, `results.csv`, `layers.csv`,
`plots/` (accuracy vs parameters/FLOPs/latency, convergence,
rank evolution). Every stage has a fine-tuned checkpoint and history; requested
scratch steps have scratch checkpoints.

Important: the ViT baseline is trained with AdamW and cosine annealing (ViT
training is not identical to ResNet's SGD setup). The comparison of
compression criteria *within* each architecture uses matched optimization
settings. FLOP counts omit normalization, activation and softmax operations
in both approximate counting schemes; actual latency is measured separately.


### Backfill scratch training for every ViT iteration

The primary command above uses `--scratch-steps 5` to reduce runtime.
That means steps 1-4 have **fine-tune only** during the main run.
If the report must compare scratch vs fine-tune **after every iteration**,
complete the original command unchanged first, then execute:

```cmd
git pull
python vit_backfill_scratch.py --device cuda --dry-run
python vit_backfill_scratch.py --device cuda
```

The backfill reads all saved ViT `result.json` architectures and trains
missing scratch stages for steps 1-4; it does not rerun previous pruning or
fine-tuning. When two jobs have identical FFN widths, split, settings and seed
(e.g. Uniform and Random at the same budget), their scratch result is the
same experiment and is reused with provenance in
`runs/vit_tiny/scratch_backfill.csv`.
It updates `runs/vit_tiny/results.csv`, `layers.csv` and graphs.
For scientific reporting, shared scratch runs are **not independent repeats**.

**Do not change the existing command to** `--scratch-steps 1 2 3 4 5`
in the current output directory after launching the original run:
the saved configuration would differ, and completed step results would not
be backfilled. Run the separate script only **after run_vit.py exits**.

## D. ViT layer-wise predictive check

Once the ViT baseline in C exists:

```cmd
python vit_layer_sensitivity.py --device cuda --finetune-epochs 5
```

As in B, separately compress each of 12 FFN blocks by 25% or 50%,
fine-tune, and compare the rank ratio against observed loss of accuracy.

Outputs in `runs/vit_layer_sensitivity/`: `results.csv`,
`rank_predicts_layer_sensitivity.png`, `correlations.json`.

## Data needed for the report

1. `runs/rank_dynamics/rank_epochs.csv` and `runs/layer_sensitivity/results.csv`
2. `runs/layer_sensitivity/correlations.json`
3. `runs/vit_tiny/baseline/rank_epochs.csv` and `runs/vit_tiny/results.csv`
4. `runs/vit_tiny/layers.csv` and `runs/vit_layer_sensitivity/results.csv`
5. `runs/vit_layer_sensitivity/correlations.json`

Plots can be regenerated from CSV; checkpoint files are **not needed** for
the written report. In the report, distinguish *rank-based proxy*
(compression target) from *empirically safe compressibility* (measured
accuracy drop): they are not the same quantity.
