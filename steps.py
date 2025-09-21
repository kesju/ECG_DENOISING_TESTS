from __future__ import annotations
from typing import List, Tuple
import numpy as np

try:  # Allow importing the module without a package context
    from .index_map import (
        Interval,
        normalize_intervals,
        invert_to_kept,
        IndexMap,
        clamp_intervals,
        merge_intervals,
    )
except ImportError:  # pragma: no cover - fallback for direct script usage
    from index_map import (  # type: ignore
        Interval,
        normalize_intervals,
        invert_to_kept,
        IndexMap,
        clamp_intervals,
        merge_intervals,
    )

# -----------------------------
# Core removal + map builder
# -----------------------------
def remove_intervals_and_build_map(x: np.ndarray, removed: List[Interval]) -> Tuple[np.ndarray, IndexMap]:
    """
    Remove samples within specified index intervals and build an index map for the kept data.

    Given a 1D sequence x and a list of intervals to remove (inclusive, in sample
    indices), this function returns a compacted array consisting of the samples
    outside those intervals and an IndexMap that translates indices between the
    original and compacted arrays.

    Parameters
    ----------
    x : numpy.ndarray
        Input array. The operation is applied along the first dimension; typically a
        1D signal. The dtype of the output is preserved.
    removed : list of Interval
        Intervals to remove, as inclusive [start, end] index pairs in the range
        [0, len(x) - 1]. Intervals are normalized (clamped to bounds, ordered, and
        merged if overlapping or adjacent) before processing.

    Returns
    -------
    y : numpy.ndarray
        The concatenation of all kept segments of x (i.e., the complement of the
        removed intervals). If no samples are kept, this is an empty array with
        the same dtype as x.
    idx_map : IndexMap
        An index mapping constructed from the kept ranges. It can be used to
        translate indices between the compacted array y and the original array x.

    Notes
    -----
    - Intervals are treated as inclusive: an interval (s, e) removes samples
      x[s:e+1].
    - The kept segments preserve their original order in x.
    - If all samples are removed, an empty IndexMap is returned.
    """
    n = len(x)
    removed = normalize_intervals(removed, n)
    kept = invert_to_kept(removed, n)
    if not kept:
        return np.array([], dtype=x.dtype), IndexMap.from_kept_ranges([])
    parts = [x[s:e+1] for (s, e) in kept]
    y = np.concatenate(parts) if len(parts) > 1 else parts[0].copy()
    idx_map = IndexMap.from_kept_ranges(kept)
    return y, idx_map

# -----------------------------
# Step 1: Remove gaps
# -----------------------------
def remove_gaps(x: np.ndarray, gaps: List[Interval]) -> Tuple[np.ndarray, IndexMap]:
    """Remove gaps from x and return (signal_without_gaps, IndexMap)."""
    if not gaps:
        # Identity map
        kept = [(0, len(x)-1)] if len(x) > 0 else []
        return x.copy(), IndexMap.from_kept_ranges(kept)
    return remove_intervals_and_build_map(x, gaps)


def remove_outliers(x: np.ndarray, outliers: List[Interval]) -> Tuple[np.ndarray, IndexMap]:
    """Remove outlier fragments from ``x`` returning the cleaned signal and map."""
    if not outliers:
        kept = [(0, len(x)-1)] if len(x) > 0 else []
        return x.copy(), IndexMap.from_kept_ranges(kept)
    return remove_intervals_and_build_map(x, outliers)


def remove_rdropouts(x: np.ndarray, r_dropouts: List[Interval]) -> Tuple[np.ndarray, IndexMap]:
    """Remove R-peak dropouts from ``x`` returning the cleaned signal and map."""
    if not r_dropouts:
        kept = [(0, len(x)-1)] if len(x) > 0 else []
        return x.copy(), IndexMap.from_kept_ranges(kept)
    return remove_intervals_and_build_map(x, r_dropouts)


def remove_motion_artifacts(x: np.ndarray, motions: List[Interval]) -> Tuple[np.ndarray, IndexMap]:
    """Remove motion artefacts from ``x`` returning the cleaned signal and map."""
    if not motions:
        kept = [(0, len(x)-1)] if len(x) > 0 else []
        return x.copy(), IndexMap.from_kept_ranges(kept)
    return remove_intervals_and_build_map(x, motions)
