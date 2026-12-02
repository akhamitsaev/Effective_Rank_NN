# Effective Rank: Architecture Search via Layer Compression

Course project: **«Поиск архитектуры через эффективный ранг: сжимаем слои до их «реальной» размерности»**.

## Step 1 — ResNet-20 baseline on CIFAR-10

This stage trains a CIFAR-style ResNet-20 from scratch. It produces a
reproducible starting checkpoint for effective-rank analysis, compression,
fine-tuning, and comparison with training from scratch. **The dataset is read
from local pickle files; nothing is downloaded automatically.**

### 1. Environment (Windows 11 / RTX 4080)

Use Python 3.10–3.12, preferably in a virtual environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the **CUDA-enabled** PyTorch and torchvision wheels using the command
for Windows from https://pytorch.org/get-started/locally/ . Then install the
remaining requirements:

```powershell
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last command must display `True` for CUDA before GPU training starts.

### 2. Prepare local CIFAR-10 files

Place the files you already have in the `data/` directory:

```text
data/
  cifar10_train_images.pickle
  cifar10_train_labels.pickle
  cifar10_test_images.pickle
  cifar10_test_labels.pickle
```

Only the two `train` files are loaded during training. The test files are
reserved for the final evaluation. The loader accepts `(N,32,32,3)`,
`(N,3,32,32)` or `(N,3072)` RGB image arrays and integer class labels.
It checks that the train files contain 50,000 matching samples and labels
between 0 and 9. **Only load pickle files from a trusted source:** pickle
deserialization can execute arbitrary code.

### 3. Smoke test (one epoch)

```powershell
python train.py --epochs 1 --batch-size 128 --workers 2 --output-dir runs/smoke
```

### 4. Baseline experiment

```powershell
python train.py --epochs 60 --batch-size 128 --lr 0.1 --seed 42 --output-dir runs/resnet20_seed42
```

Training uses a deterministic split of the **local CIFAR-10 training set**:
45,000 samples for training and 5,000 for validation. The official 10,000-image
test set is deliberately untouched during model selection. The learning rate
uses cosine annealing; training uses SGD with momentum, standard CIFAR-10
augmentation, and mixed precision on CUDA.

Results in `runs/resnet20_seed42/`:

| File | Contents |
| --- | --- |
| `best.pt` | Model checkpoint with best validation accuracy |
| `last.pt` | Latest epoch, model, optimizer and scheduler states |
| `history.csv` | Train/validation loss and accuracy, runtime, learning rate |
| `config.json` | Parameters, PyTorch version and GPU used |
| `split.pt` | Train/validation indices for later fair comparisons |

To continue an interrupted run, use the **same** epochs and output directory:

```powershell
python train.py --epochs 60 --batch-size 128 --lr 0.1 --seed 42 --output-dir runs/resnet20_seed42 --resume runs/resnet20_seed42/last.pt
```

Do not change hyperparameters or the split when resuming. CUDA training may
still have small nondeterministic differences between runs; seeds and the exact
data split are recorded. The default of 60 epochs is a time-budget compromise,
not a claim of state-of-the-art CIFAR-10 performance.

## Step 2 — Effective rank of layer activations

After baseline training, run the analysis using its **best checkpoint**:

```powershell
python measure_rank.py --checkpoint runs/resnet20_15ep/best.pt --device cuda --batch-size 128 --workers 4 --output-dir runs/rank_50ep
```

The name `resnet20_15ep` above is the folder used for the 50-epoch run. Change
the path if your baseline was saved elsewhere. To quickly check the script on
256 validation images, add `--max-images 256`; omit it for the full experiment.

The script uses the **same 5,000 validation examples** saved in `split.pt`,
without training augmentations, and measures activations of the first
convolution (`conv1`) in each of the nine residual blocks. These internal
channel dimensions are convenient targets for later structural compression:
reducing them need not change the residual shortcut width.

We compare two standard ways to form the activation matrix `X`:

1. **Pooled:** one vector of channel averages per image (`N x C`).
2. **Spatial:** one channel vector per spatial position (`N*H*W x C`).

The effective rank is `exp(-sum(p * log(p)))`, where `p` contains the normalized
singular values of the centered `X` (Roy & Vetterli, 2007). Instead of saving
large activation matrices, the script accumulates their channel Gram matrices
`X.T @ X` and computes the same singular values from their eigenvalues.

Results in `runs/rank_50ep/`:

| File | Contents |
| --- | --- |
| `ranks.csv` | Effective ranks and rank/channel ratios for both methods |
| `ranks.png` | Layer-wise plots of effective rank and normalized rank |

**Important:** An effective rank of, for example, 12 does not prove that a
16-channel layer can be reduced to exactly 12 channels without loss. The next
step is to test compression experimentally and compare against matched-size
baselines (e.g., uniform width reduction) using accuracy, parameters, FLOPs,
and inference time.

## Step 3–4 — Compression, fine-tuning, and training from scratch

We compare four methods at **18%, 30%, and 45%** target parameter reduction:

- **Spatial / Pooled:** scale the respective measured ranks to meet the same
  parameter budget; the nine internal convolution widths may differ.
- **Uniform:** reduce all nine internal widths proportionally.
- **Random:** use the same layer widths as Uniform but choose surviving filters
  randomly instead of by L1 norm.

To isolate the choice of layer widths, the pretrained filters kept by Spatial,
Pooled, and Uniform are selected by their L1 weight norm (Li et al., 2017).
The residual shortcut dimensions and the number of output classes remain
unchanged. When training from scratch, Uniform and Random have the **same
architecture**; their separately trained results serve as a reproducibility
check, not as two different architecture-search methods.

First, inspect all 12 proposed architectures **without training**:

```powershell
python run_compression.py --checkpoint runs/resnet20_15ep/best.pt --ranks runs/rank_50ep/ranks.csv --dry-run
```

For a short first experiment, run Spatial and Pooled at an 18% budget:

```powershell
python run_compression.py --checkpoint runs/resnet20_15ep/best.pt --ranks runs/rank_50ep/ranks.csv --budgets 18 --methods spatial pooled --modes finetune scratch
```

Then run the **full comparison** (completed experiments are skipped):

```powershell
python run_compression.py --checkpoint runs/resnet20_15ep/best.pt --ranks runs/rank_50ep/ranks.csv
```

Defaults: 50 epochs for training from scratch (SGD, LR=0.1), 15 epochs for
fine-tuning (SGD, LR=0.01), batch size 128, four data-loading workers, seed 42.
The original 45k/5k training/validation split is reused; test images are not
loaded. Fine-tuning starts with surviving pretrained weights; scratch training
starts with new random weights.

Results are stored under `runs/compression/`:

- `summary.csv`: best validation accuracy, parameter count, approximate FLOPs
  (convolution and linear operations), single-image latency, training time.
- `accuracy_vs_size.png`: accuracy versus parameters and FLOPs.
- `<method>_p<budget>_<mode>_s42/`: best checkpoint, epoch history, and result.

Different methods may have slightly different parameter counts because channel
widths are integers. The script reports the **actual** percentage of reduction.
The best checkpoints include their compressed channel widths. To re-measure
their effective ranks in the iterative stage, pass `--split` with the original
`runs/resnet20_15ep/split.pt` to `measure_rank.py`.

## Primary course materials

- `On-Point-RND/Efficient-Models-course-ITMO-2026/week_NAS_TPE/NAS lecture - ITMO.pdf`
- `On-Point-RND/Efficient-Models-course-ITMO-2026/week_pruning_base/Pruning 10.26.pdf`
- `On-Point-RND/Efficient-Models-course-ITMO-2026/week_pruning_base/Pruning_Seminar_10_2026.ipynb`

## Step 5 — Iterative compression and convergence

The new `run_iterative.py` performs the main research experiment. Unlike the
earlier `run_compression.py` (one-shot budgets of 18/30/45%), it **recalculates
effective rank after each fine-tuning step**, then narrows the *current* model.
No fixed compression percentages are required.

For each layer with `C` channels and freshly measured effective rank `R`:

```text
new_width = min(C, max(ceil(R), ceil((C + R) / 2)))
```

This is a deliberately simple half-gap update inspired by gradual pruning,
**not a published optimal effective-rank step rule**. An example with changing
ranks is `64 -> 55 -> 50 -> 47 -> 46 -> 45`. The algorithm stops after five
steps or when every measured layer is within one channel of its estimated rank.
Rank is a *proxy*, not a guarantee of lossless compression.

Every iteration includes the following:

1. Spatial and Pooled rank-driven architectures are narrowed separately.
2. Uniform, Random, and normalized-L1 pruning are run at **matched parameter
   budgets**, each continuing from its own previously pruned checkpoint.
3. All compressed networks are fine-tuned. **Each new architecture is also
   trained from scratch**, using the same 50-epoch configuration as the original
   ResNet-20. Random and Uniform share scratch results if their widths and
   random initialization coincide: random filter selection has no meaning
   when all weights are freshly initialized.
4. Both ranks are remeasured on the same fixed validation subset.
5. Accuracy, parameter count, FLOPs, batch-1 GPU latency, the current and
   estimated rank-based compression, changes in ranks/widths, and convergence
   indicators are saved for every step.

First inspect **only the initial architectures**, without data or training:

```powershell
python run_iterative.py --checkpoint runs/resnet20_15ep/best.pt --ranks runs/rank_50ep/ranks.csv --dry-run
```

Small initial run (one rank method, one step, no scratch or controls):

```powershell
python run_iterative.py --checkpoint runs/resnet20_15ep/best.pt --ranks runs/rank_50ep/ranks.csv --methods spatial --baselines --max-steps 1 --finetune-epochs 2 --no-scratch --no-one-shot --output-dir runs/iterative_smoke
```

**Full five-step experiment**, including fine-tune, scratch, matched baselines,
and direct one-shot compression:

```powershell
python run_iterative.py --checkpoint runs/resnet20_15ep/best.pt --ranks runs/rank_50ep/ranks.csv --max-steps 5 --finetune-epochs 15 --epochs 50 --batch-size 128 --workers 4 --device cuda --output-dir runs/iterative
```

The script needs the same `data/` folder and the original
`runs/resnet20_15ep/split.pt`. It does not use the CIFAR-10 test split.
Completed **steps** are skipped when rerunning with exactly the same settings;
interrupted training inside a step restarts that stage. Run configurations
are saved and checked to prevent accidentally mixing experiments.

Files produced:

| File | Contents |
| --- | --- |
| `baseline.json` | Original accuracy, parameter count, FLOPs and latency |
| `config.json` | Full experiment settings and PyTorch/CUDA device |
| `results.csv` | One row per method and iteration, with calculated and real compression, both accuracies, model size/speed and convergence |
| `layers.csv` | All nine layer ranks before pruning, after fine-tune and after scratch, including channel-to-rank gaps |
| `plots/` | Accuracy versus parameters/FLOPs/latency; compression limits and convergence; layer-wise rank trajectories |
| `<reference>/<method>/step_<N>/finetune/` | Fine-tuned checkpoint, history and detailed stage metrics |
| `<reference>/<method>/step_<N>/scratch/` | Scratch-trained checkpoint and history (where necessary) |
| `one_shot/<reference>/` | Direct-to-rank comparison from the original checkpoint |

`erank_limit_after_pct` estimates *how much of the original parameter count
could be removed if every measured hidden width were immediately reduced to
its rounded effective rank*. `compression_total_pct` is the **actual** removed
fraction. Their difference and the per-layer gaps make convergence visible.

The **separate follow-up experiment** on effective-rank dynamics *during
training epochs* (rather than between pruning iterations) is not part of this
script.


## Final research results (December 2026)

This section completes the original pipeline with ViT-Tiny, training-time rank
dynamics, layer-wise sensitivity, and the 3-step ResNet continuation. The
research project retains its original title:

**«Поиск архитектуры через эффективный ранг: сжимаем слои до их «реальной» размерности»**

### What was tested

* **ResNet-20 / CIFAR-10:** nine internal \`conv1\` widths; baseline 272,474
  parameters, 91.82% validation accuracy. Five standard half-gap iterative
  steps, with uniform/random/L1 controls at matched parameter budgets and
  fine-tuning + training from scratch; three additional *ERank-only fine-tuning*
  steps with fractions 75% / 90% / 100% of each current rank gap.
* **ViT-Tiny / CIFAR-10:** twelve FFN hidden widths; embedding 192, 3 attention
  heads, twelve blocks, 4x4 patches; baseline 5,362,762 parameters, 81.20%
  validation accuracy. Five iterative steps with uniform/random/L1 controls,
  fine-tuning on every step, and scratch training on **step 5 and one-shot only**.
* **Layer sensitivity:** one layer at a time, retaining 75% or 50% of its
  original hidden width. The same L1-based neuron/filter selection is used
  for every candidate. ResNet-20: 9 layers × 2 fractions = 18 ablations;
  ViT-Tiny: 12 × 2 = 24 ablations. These are exploratory tests, not proofs
  of safe per-layer pruning.
* **Rank dynamics:** eight fixed training checkpoints (epochs 0, 1, 5, 10, 20,
  30, 40, 50). Both Spatial and Pooled variants are recorded on fixed validation
  subsets (ResNet 5,000; ViT 1,000 images).

All training uses the original deterministic CIFAR-10 **45,000 train /
5,000 validation** split (seed 42). The official CIFAR-10 test set was not used
for tuning. Experiments ran on an NVIDIA GeForce RTX 4080 with
**PyTorch 2.8.0+cu129** (Windows 11). The default dependencies in
\`requirements.txt\` are version *ranges*, not a fully locked environment;
this and GPU nondeterminism limit bit-for-bit reproducibility.

### Final reference outcomes (validation set)

| Architecture / experiment | Parameter reduction | Accuracy after fine-tuning | Rank-convergence summary |
| --- | ---: | ---: | --- |
| ResNet-20 Spatial, step 8 | 43.97% | 90.76% | 6 of 9 layers stable |
| ResNet-20 Pooled, step 8 | 75.50% | 89.40% | 8 of 9 layers stable; *practical*, not strict convergence |
| ViT-Tiny Spatial, step 5 | 39.48% | 80.06% | Not converged |
| ViT-Tiny Pooled, step 5 | 49.34% | 79.46% | Not converged |

At the **matched Pooled step-5 budget**, ResNet-20 Random achieved 90.66%
versus Pooled ERank 90.04%; on ViT-Tiny, Random achieved 80.12%
versus Pooled ERank 79.46%. Thus rank-based selection does **not** consistently
beat simple pruning baselines. ViT Pooled reduced calculated FLOPs by 47%
but increased measured batch-1 latency from 4.965 to 5.436 ms on this GPU.
Rank/width versus layer accuracy-drop Spearman correlations were between
−0.142 and +0.151 in the single-seed layer-sensitivity experiments.

These values are *observations*, not significance-tested population results.
ERank is a **heuristic architecture target**, not a proven safe pruning bound.

### Reproduce the final experiments

Install CUDA-enabled PyTorch/torchvision first (see Environment section);
then \`pip install -r requirements.txt\`. From the repository root, with the
four local CIFAR-10 pickle files in \`data/\`:

\`\`\`powershell
# Training the ResNet checkpoint and validation split (one-time, 50 epochs)
python train.py --epochs 50 --batch-size 128 --workers 4 --lr 0.1 --seed 42 --output-dir runs/resnet20_15ep

# Initial activation ranks for full-width ResNet-20
python measure_rank.py --checkpoint runs/resnet20_15ep/best.pt --output-dir runs/rank_50ep --device cuda --workers 4

# Original iterative 5-step comparison, including scratch and baselines
python run_iterative.py --checkpoint runs/resnet20_15ep/best.pt --ranks runs/rank_50ep/ranks.csv --max-steps 5 --finetune-epochs 15 --epochs 50 --batch-size 128 --workers 4 --device cuda --output-dir runs/iterative

# Three additional aggressive steps, ONLY for ERank (steps 6-8)
python finish_iterative.py --device cuda

# ResNet-20 rank dynamics across training epochs and per-layer sensitivity
python rank_dynamics.py --device cuda
python layer_sensitivity.py --device cuda --finetune-epochs 5

# ViT-Tiny 5-step experiment. Scratch: step 5 and one-shot, not steps 1-4
python run_vit.py --device cuda --epochs 50 --steps 5 --finetune-epochs 15 --scratch-steps 5 --batch-size 128 --workers 4

# ViT-Tiny layer sensitivity (24 single-layer perturbations, 5-epoch FT)
python vit_layer_sensitivity.py --device cuda --finetune-epochs 5
\`\`\`

For smoke tests before the expensive training runs, use
\`python run_vit.py --dry-run\` and
\`python layer_sensitivity.py --dry-run\`.
Existing completed iterative steps are skipped when the same configuration
is rerun. Incomplete training *inside* a step restarts that stage.
\`rank_dynamics.py\` is a new complete training run and refuses to overwrite
existing output by default. Some commands take substantial GPU time.

The recorded **five-epoch** ViT sensitivity experiment is in
\`runs/vit_layer_sensitivity/\`. Do not mix it with the optional
15-epoch sensitivity protocol in the same output directory.

### Final result locations

| Question | Results |
| --- | --- |
| Original ResNet-20 baseline | \`runs/resnet20_15ep/history.csv\`, \`config.json\`, \`best.pt\`, \`split.pt\` |
| Full ResNet iterative protocol | \`runs/iterative/results.csv\`, \`layers.csv\`, \`plots/\` |
| ResNet rank per training epoch | \`runs/rank_dynamics/rank_epochs.csv\`, \`rank_epochs_*.png\` |
| ResNet per-layer sensitivity | \`runs/layer_sensitivity/results.csv\`, \`correlations.json\`, \`rank_predicts_layer_sensitivity.png\` |
| ViT baseline, per-epoch rank and compression | \`runs/vit_tiny/baseline/rank_epochs.csv\`, \`runs/vit_tiny/results.csv\`, \`layers.csv\`, \`plots/\` |
| ViT per-layer sensitivity | \`runs/vit_layer_sensitivity/results.csv\`, \`correlations.json\`, \`rank_predicts_layer_sensitivity.png\` |

### Research connections and limitations

1. **Roy & Vetterli (2007):** effective rank is entropy of *normalized singular
   values* of the centered feature matrix.
   https://zenodo.org/records/40328
2. **Li et al. (2017):** structured L1-style filter pruning motivates dense
   neuron/filter removal. https://arxiv.org/abs/1608.08710
3. **Lin et al. (2020), HRank:** importance of individual feature maps by
   matrix rank, a related but *different* pruning criterion.
   https://arxiv.org/abs/2002.10179
4. **Garrido et al. (2023), RankMe:** spectral rank of dataset embeddings,
   not a direct channel-pruning rule.
   https://proceedings.mlr.press/v202/garrido23a.html
5. **Liu et al. (2019):** importance of training a pruned architecture
   **from scratch** as a control.
   https://arxiv.org/abs/1810.05270
6. **Dosovitskiy et al. (2021):** Vision Transformer motivation for the
   second model family. https://arxiv.org/abs/2010.11929
7. **Smirnov et al. (2026):** image richness / training-data selection
   using entropy of **channel covariance eigenvalues**. Unlike our
   singular-value-based channel compression, their statistic is per-image
   and their objective is selecting samples, not narrowing layers.
   https://arxiv.org/abs/2607.19315

**Limitations:** one seed, no independent official CIFAR-10 test measurement,
no cross-run inference-latency confidence intervals, limited layer counts for
Spearman correlations, different ERank sampling schemes between CNN and ViT,
and absent Network Slimming, Taylor, HRank and SVD **as experimental controls**.
The listed related works were *not all reimplemented* in this project. A
low-ERank layer is not guaranteed to tolerate narrowing to exactly ⌈ERank⌉.

**Scientific conclusion:** ERank is a useful diagnostic and architecture-search
heuristic, but this experiment does not show it universally outperforming
classical pruning or guaranteeing actual GPU speedups.
