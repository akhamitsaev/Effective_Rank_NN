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

## Next stage

Collect layer activations from `best.pt`, measure effective rank via SVD, and
use the ranks to choose a layer-wise compression budget. Compare at matched
parameter/FLOP budgets against uniform compression and other pruning baselines.

## Primary course materials

- `On-Point-RND/Efficient-Models-course-ITMO-2026/week_NAS_TPE/NAS lecture - ITMO.pdf`
- `On-Point-RND/Efficient-Models-course-ITMO-2026/week_pruning_base/Pruning 10.26.pdf`
- `On-Point-RND/Efficient-Models-course-ITMO-2026/week_pruning_base/Pruning_Seminar_10_2026.ipynb`
