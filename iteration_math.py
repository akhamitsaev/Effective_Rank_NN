"""Small, testable calculations for gradual effective-rank compression."""

import math


def rank_widths(widths: list[int], ranks: list[float]) -> list[int]:
    """Estimated final channel widths, not a guarantee of preserved accuracy."""
    if len(widths) != len(ranks):
        raise ValueError("Widths and ranks must have the same length")
    return [min(width, max(1, math.ceil(rank)))
            for width, rank in zip(widths, ranks)]


def next_widths(widths: list[int], ranks: list[float]) -> list[int]:
    """Move halfway toward freshly measured effective ranks (rounded upward)."""
    targets = rank_widths(widths, ranks)
    return [min(width, max(target, math.ceil((width + rank) / 2)))
            for width, rank, target in zip(widths, ranks, targets)]


def convergence(widths: list[int], ranks: list[float]) -> dict:
    """One channel is the natural resolution of width measurements."""
    targets = rank_widths(widths, ranks)
    gaps = [width - target for width, target in zip(widths, targets)]
    return {"remaining_channels": sum(gaps),
            "max_layer_gap": max(gaps),
            "stable_layers": sum(gap <= 1 for gap in gaps),
            "converged": all(gap <= 1 for gap in gaps)}


def compression_percent(parameters: int, original_parameters: int) -> float:
    return 100 * (1 - parameters / original_parameters)
