"""Build narrower ResNet-20 models with matched parameter budgets."""

import csv
import math
from pathlib import Path

import torch

from src.models.resnet20 import resnet20


BLOCKS = [f"layer{stage}.{block}" for stage in (1, 2, 3) for block in range(3)]
FULL_WIDTHS = [16] * 3 + [32] * 3 + [64] * 3


def load_ranks(path: Path) -> dict[str, list[float]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    ranks = {"spatial": [], "pooled": []}
    by_name = {row["layer"]: row for row in rows}
    for block, original_width in zip(BLOCKS, FULL_WIDTHS):
        row = by_name[f"{block}.conv1"]
        if int(row["channels"]) != original_width:
            raise ValueError(f"Unexpected channel count in {block}")
        for method in ranks:
            ranks[method].append(float(row[f"erank_{method}"]))
    return ranks


def parameter_count(base_model, widths: list[int]) -> int:
    """Count parameters after narrowing each block's conv1/bn1/conv2."""
    parameters = sum(p.numel() for p in base_model.parameters())
    for name, new_width in zip(BLOCKS, widths):
        block = base_model.get_submodule(name)
        original_width = block.conv1.out_channels
        kernel1 = block.conv1.kernel_size[0] * block.conv1.kernel_size[1]
        kernel2 = block.conv2.kernel_size[0] * block.conv2.kernel_size[1]
        parameters -= (original_width - new_width) * (
            block.conv1.in_channels * kernel1 + block.conv2.out_channels * kernel2 + 2
        )
    return parameters


def choose_widths(base_model, ranks: dict[str, list[float]], method: str,
                  budget: int) -> list[int]:
    """Match a parameter budget by scaling ranks (or original widths)."""
    original_parameters = parameter_count(base_model, FULL_WIDTHS)
    target_parameters = round(original_parameters * (1 - budget / 100))

    # Random pruning uses the same widths as Uniform, but keeps random filters.
    # This avoids accidentally reducing a whole residual block to 1 channel.
    reference = FULL_WIDTHS if method in ("uniform", "random") else ranks[method]

    def scaled_widths(scale: float) -> list[int]:
        return [min(original, max(1, math.ceil(scale * value)))
                for original, value in zip(FULL_WIDTHS, reference)]

    low, high = 0.0, max(a / b for a, b in zip(FULL_WIDTHS, reference)) + 1.0
    for _ in range(50):
        middle = (low + high) / 2
        if parameter_count(base_model, scaled_widths(middle)) > target_parameters:
            high = middle
        else:
            low = middle

    candidates = [scaled_widths(low), scaled_widths(high)]
    widths = min(candidates, key=lambda w: abs(parameter_count(base_model, w)
                                               - target_parameters))

    # One-channel corrections compensate for integer rounding of widths.
    while True:
        current_error = abs(parameter_count(base_model, widths) - target_parameters)
        best_widths = widths
        for index in range(len(widths)):
            for change in (-1, 1):
                new_width = widths[index] + change
                if not 1 <= new_width <= FULL_WIDTHS[index]:
                    continue
                candidate = widths.copy()
                candidate[index] = new_width
                if abs(parameter_count(base_model, candidate) - target_parameters) < current_error:
                    best_widths = candidate
                    current_error = abs(parameter_count(base_model, candidate) - target_parameters)
        if best_widths is widths:
            return widths
        widths = best_widths


def copy_pruned_weights(base_model, compressed_model, widths: list[int],
                        random_channels: bool, seed: int) -> None:
    """Keep complete filters in conv1 and matching inputs in conv2."""
    state = {name: value.clone() for name, value in base_model.state_dict().items()}

    for number, (name, width) in enumerate(zip(BLOCKS, widths)):
        weights = state[f"{name}.conv1.weight"]
        if random_channels:
            generator = torch.Generator().manual_seed(seed + number)
            indices = torch.randperm(weights.shape[0], generator=generator)[:width]
        else:
            importance = weights.abs().sum(dim=(1, 2, 3))
            indices = torch.argsort(importance, descending=True)[:width]
        indices = indices.sort().values

        state[f"{name}.conv1.weight"] = weights[indices].clone()
        for field in ("weight", "bias", "running_mean", "running_var"):
            key = f"{name}.bn1.{field}"
            state[key] = state[key][indices].clone()
        key = f"{name}.conv2.weight"
        state[key] = state[key][:, indices].clone()

    compressed_model.load_state_dict(state)


def build_compressed_model(base_model, widths: list[int],
                           method: str, seed: int):
    model = resnet20(hidden_channels=widths)
    copy_pruned_weights(base_model, model, widths, method == "random", seed)
    expected = parameter_count(base_model, widths)
    actual = sum(p.numel() for p in model.parameters())
    if expected != actual:
        raise RuntimeError(f"Parameter count mismatch: {expected} vs {actual}")
    return model


def model_widths(model) -> list[int]:
    return [model.get_submodule(block).conv1.out_channels for block in BLOCKS]


def matched_uniform_widths(model, target_parameters: int) -> list[int]:
    """Uniformly narrow the current model to match a reference parameter count."""
    old = model_widths(model)

    def widths_at(scale):
        return [max(1, math.ceil(width * scale)) for width in old]

    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        if parameter_count(model, widths_at(middle)) > target_parameters:
            high = middle
        else:
            low = middle

    widths = min((widths_at(low), widths_at(high)),
                 key=lambda candidate: abs(parameter_count(model, candidate)
                                           - target_parameters))

    # Channel counts are integers, so correct the closest width one channel
    # at a time until no single change improves the parameter-budget match.
    while True:
        best = widths
        best_error = abs(parameter_count(model, widths) - target_parameters)
        for index, current in enumerate(widths):
            for change in (-1, 1):
                proposed = current + change
                if not 1 <= proposed <= old[index]:
                    continue
                candidate = widths.copy()
                candidate[index] = proposed
                error = abs(parameter_count(model, candidate) - target_parameters)
                if error < best_error:
                    best, best_error = candidate, error
        if best is widths:
            return widths
        widths = best


def matched_l1_widths(model, target_parameters: int) -> list[int]:
    """Remove globally low-L1 filters, normalized within each layer."""
    widths = model_widths(model)
    candidates = []
    for index, name in enumerate(BLOCKS):
        weights = model.get_submodule(name).conv1.weight.detach()
        norms = weights.abs().sum(dim=(1, 2, 3)).cpu()
        mean = norms.mean().clamp_min(1e-12)
        scores = (norms / mean).tolist()
        # Keep at least one filter per layer.
        candidates.extend((score, index) for score in sorted(scores)[:-1])
    candidates.sort(key=lambda item: item[0])

    for _score, index in candidates:
        if widths[index] <= 1:
            continue
        old_error = abs(parameter_count(model, widths) - target_parameters)
        proposed = widths.copy()
        proposed[index] -= 1
        new_error = abs(parameter_count(model, proposed) - target_parameters)
        if new_error > old_error:
            break
        widths = proposed
    return widths
