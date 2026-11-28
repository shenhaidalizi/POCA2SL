"""Exact grouped Shapley values for a small, fully enumerated modality game."""

from __future__ import annotations

import math

import numpy as np


def coalition_membership(n_groups: int) -> np.ndarray:
    """Return a mask matrix ordered by integer coalition bit mask."""

    masks = np.arange(1 << n_groups, dtype=np.uint16)[:, None]
    bits = np.arange(n_groups, dtype=np.uint16)[None, :]
    return ((masks >> bits) & 1).astype(bool)


def exact_group_shapley(
    coalition_values: np.ndarray,
    *,
    n_groups: int,
) -> np.ndarray:
    """Compute exact Shapley values from all ``2**n_groups`` coalition values.

    The final axis must be ordered by integer coalition bit mask, with group
    ``i`` represented by bit ``i``. Leading dimensions are preserved.
    """

    values = np.asarray(coalition_values, dtype=np.float64)
    expected = 1 << n_groups
    if values.shape[-1] != expected:
        raise ValueError(f"expected {expected} coalitions, found {values.shape[-1]}")
    output = np.zeros(values.shape[:-1] + (n_groups,), dtype=np.float64)
    denominator = math.factorial(n_groups)
    for group in range(n_groups):
        bit = 1 << group
        for coalition in range(expected):
            if coalition & bit:
                continue
            size = coalition.bit_count()
            weight = (
                math.factorial(size)
                * math.factorial(n_groups - size - 1)
                / denominator
            )
            output[..., group] += weight * (
                values[..., coalition | bit] - values[..., coalition]
            )
    return output


def completeness_error(
    coalition_values: np.ndarray,
    shapley_values: np.ndarray,
) -> np.ndarray:
    """Return signed local-accuracy residuals for the empty/full coalition."""

    values = np.asarray(coalition_values, dtype=np.float64)
    shapley = np.asarray(shapley_values, dtype=np.float64)
    return values[..., 0] + shapley.sum(axis=-1) - values[..., -1]
