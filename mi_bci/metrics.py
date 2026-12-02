"""Scoring helpers that do not depend on MNE."""

from __future__ import annotations

import numpy as np


def codes_to_labels(codes, event_id: dict) -> np.ndarray:
    """Map raw event codes onto 0 .. n_classes-1 in ``event_id`` order.

    Class order follows the order of ``event_id``. Codes are not shifted
    by a constant: rest/left/right stored as 1/2/3 stay three distinct
    non-negative labels, in that class order.
    """
    code_to_index = {int(code): index for index, code in enumerate(event_id.values())}
    unknown = sorted({int(code) for code in codes} - set(code_to_index))
    if unknown:
        raise KeyError(f"Event codes {unknown} are not in event_id {event_id}")
    return np.asarray([code_to_index[int(code)] for code in codes], dtype=int)


def majority_chance(labels) -> float:
    """Accuracy of always predicting the most common class."""
    labels = np.asarray(labels)
    if labels.size == 0:
        raise ValueError("Cannot score an empty label vector")
    _, counts = np.unique(labels, return_counts=True)
    return float(counts.max() / counts.sum())
