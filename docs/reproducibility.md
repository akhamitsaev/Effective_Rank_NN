# Воспроизведение экспериментов

Окружение исходного запуска: **Windows 11, RTX 4080, Python 3.11, PyTorch 2.8.0+cu129**. Зависимости `requirements.txt` заданы диапазонами, а не lock-файлом. Поэтому побитовое совпадение результатов на другом GPU/версии CUDA не обещается.

## Установка

```powershell
git clone https://github.com/akhamitsaev/Effective_Rank_NN.git
cd Effective_Rank_NN
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Установите CUDA-сборку PyTorch, подходящую к драйверу, по [официальной инструкции](https://pytorch.org/get-started/locally/).

Данные помещаются в `data/cifar10_train_images.pickle` и `data/cifar10_train_labels.pickle` — **50 000 обучающих** RGB-изображений CIFAR-10 размером 32×32 и соответствующие метки. Код не скачивает датасет. Pickle из недоверенных источников открывать нельзя.

## Проверка без обучения

```powershell
python -m unittest discover -s tests -v
python -m experiments.stage_03_compression.run_vit --dry-run
```

## Основная серия ResNet-20

```powershell
python -m experiments.stage_01_baseline.train --epochs 50 --batch-size 128 --workers 4 --seed 42 --output-dir runs/resnet20_15ep --device cuda
python -m experiments.stage_02_rank_analysis.measure_rank --checkpoint runs/resnet20_15ep/best.pt --output-dir runs/rank_50ep --device cuda
python -m experiments.stage_03_compression.run_iterative --checkpoint runs/resnet20_15ep/best.pt --ranks runs/rank_50ep/ranks.csv --max-steps 5 --finetune-epochs 15 --epochs 50 --batch-size 128 --workers 4 --device cuda --output-dir runs/iterative
python -m experiments.stage_03_compression.finish_iterative --device cuda
```

Историческое имя каталога `resnet20_15ep` не отражает фактическую длину **50 эпох** у исходной модели. Дополнительные итерации 6–8 запускают только два ранговых метода и fine-tune.

## Ранг по эпохам и чувствительность ResNet

```powershell
python -m experiments.stage_02_rank_analysis.rank_dynamics --device cuda
python -m experiments.stage_04_sensitivity.layer_sensitivity --device cuda --finetune-epochs 5
```

`rank_dynamics.py` обучает **новую ResNet-20 на 50 эпох** с измерениями на эпохах 0/1/5/10/20/30/40/50 и не перезаписывает существующий `runs/rank_dynamics`. `layer_sensitivity.py`: 18 однослойных опытов, 5 эпох fine-tune.

## ViT-Tiny: пять итераций и проверка FFN

```powershell
python -m experiments.stage_03_compression.run_vit --device cuda --epochs 50 --steps 5 --finetune-epochs 15 --scratch-steps 5 --batch-size 128 --workers 4
python -m experiments.stage_04_sensitivity.vit_layer_sensitivity --device cuda --finetune-epochs 5
```

ViT использует тот же split, который создан при обучении ResNet: `runs/resnet20_15ep/split.pt`. Для расчёта ранга ViT используется 1 000 изображений. Scratch выполнялся **только на шаге 5 и для One-shot**, а отдельные тесты чувствительности FFN используют **5 эпох fine-tune**, не 15. Команда с `--finetune-epochs 15` для чувствительности не входит в итоговый протокол.

## Что создаётся

| Каталог | Содержимое |
|---|---|
| `runs/iterative/` | `results.csv`, `layers.csv`, `baseline.json`, `plots/`; checkpoints и истории по шагам |
| `runs/rank_dynamics/` | `rank_epochs.csv`, `training_history.csv`, графики |
| `runs/layer_sensitivity/` | `results.csv`, `correlations.json`, графики |
| `runs/vit_tiny/` | `baseline/`, `results.csv`, `layers.csv`, `plots/` |
| `runs/vit_layer_sensitivity/` | `results.csv`, `correlations.json`, графики |

Папки `data/` и `runs/` исключены из репозитория; для просмотра выводов без полного повторения обучения есть `results/основные_точки.csv` и изображения `assets/`.

Завершённые итерации можно пропускать при повторном запуске **с неизменными параметрами**. Если выполнение прервано посреди fine-tune/scratch, этот этап может потребовать полного повторения. Несовместимые настройки в том же каталоге ViT блокируются проверкой конфигурации.

**Ограничения:** один seed, только валидационные метрики, приблизительные FLOPs и аппаратно-зависимые замеры задержки. Dockerfile для этого проекта не заявлен как проверенный способ воспроизведения.
