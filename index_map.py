from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

Interval = Tuple[int, int]

def project_samples(samples: np.ndarray, forward_map: IndexMap) -> np.ndarray:
    """Project indices defined on the forward map output back to its input domain."""
    projected = []
    for sample in samples:
        mapped = forward_map.project_intervals_output_to_input([(int(sample), int(sample))])
        if not mapped:
            raise ValueError(f"Sample {sample} not present in the provided map.")
        projected.append(mapped[0][0])
    return np.asarray(projected, dtype=int)


def normalize_intervals(intervals: List[Interval], length: int | None = None) -> List[Interval]:
    """Sort, clamp (if length given), and merge overlapping intervals."""
    if not intervals:
        return []
    xs = []
    for a, b in intervals:
        s, e = (int(a), int(b))
        if s > e:
            s, e = e, s
        xs.append((s, e))
    xs.sort(key=lambda x: x[0])
    # clamp
    if length is not None:
        xs = [(max(0, s), min(length-1, e)) for (s, e) in xs if s < length and e >= 0]
        if not xs:
            return []
    # merge
    merged = []
    cs, ce = xs[0]
    for s, e in xs[1:]:
        if s <= ce + 1:
            ce = max(ce, e)
        else:
            merged.append((cs, ce))
            cs, ce = s, e
    merged.append((cs, ce))
    return merged

def merge_intervals(intervals: List[Interval], merge_gap: int = 0) -> List[Interval]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    out = []
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce + merge_gap + 1:
            ce = max(ce, e)
        else:
            out.append((cs, ce))
            cs, ce = s, e
    out.append((cs, ce))
    return out

def clamp_intervals(intervals: List[Interval], length: int) -> List[Interval]:
    return normalize_intervals(intervals, length)

def invert_to_kept(removed: List[Interval], length: int) -> List[Interval]:
    """From removed intervals build kept intervals covering [0, length-1] not in removed."""
    removed = normalize_intervals(removed, length)
    if not removed:
        return [(0, length-1)]
    kept = []
    cur = 0
    for s, e in removed:
        if cur < s:
            kept.append((cur, s-1))
        cur = e + 1
    if cur < length:
        kept.append((cur, length-1))
    return kept

@dataclass
class IndexMap:
    """Mapping between input and output after removing intervals.
    Stores kept spans: tuples of (in_start, in_end, out_start, out_end).
    """
    kept: List[Tuple[int, int, int, int]]

    @staticmethod
    def from_kept_ranges(kept_in: List[Interval]) -> "IndexMap":
        kept_out = []
        out_pos = 0
        for (s, e) in kept_in:
            L = e - s + 1
            kept_out.append((s, e, out_pos, out_pos + L - 1))
            out_pos += L
        return IndexMap(kept_out)

    @staticmethod
    def from_removed_ranges(removed_in: List[Interval], in_len: int) -> "IndexMap":
        kept_in = invert_to_kept(removed_in, in_len)
        return IndexMap.from_kept_ranges(kept_in)

    def project_intervals_input_to_output(self, intervals_in: List[Interval]) -> List[Interval]:
        """Map intervals defined on input indices to output indices."""
        if not intervals_in:
            return []
        res = []
        for (s, e) in intervals_in:
            cur = s
            while cur <= e:
                for (si, ei, so, eo) in self.kept:
                    if si <= cur <= ei:
                        # map this chunk within [si, ei]
                        off = cur - si
                        chunk_end = min(e, ei)
                        out_s = so + off
                        out_e = so + (chunk_end - si)
                        res.append((out_s, out_e))
                        cur = chunk_end + 1
                        break
                else:
                    # current point lies in removed region -> skip to next kept
                    next_kept = None
                    for (si2, ei2, so2, eo2) in self.kept:
                        if si2 > cur:
                            next_kept = si2
                            break
                    if next_kept is None:
                        cur = e + 1
                    else:
                        cur = next_kept
        return normalize_intervals(res)

    def project_intervals_output_to_input(self, intervals_out: List[Interval]) -> List[Interval]:
        """Map intervals defined on output indices back to input indices."""
        if not intervals_out:
            return []
        res = []
        for (s, e) in intervals_out:
            cur = s
            while cur <= e:
                for (si, ei, so, eo) in self.kept:
                    if so <= cur <= eo:
                        off = cur - so
                        chunk_end = min(e, eo)
                        in_s = si + off
                        in_e = si + (chunk_end - so)
                        res.append((in_s, in_e))
                        cur = chunk_end + 1
                        break
                else:
                    # out of any kept region (shouldn't happen)
                    cur = e + 1
        return normalize_intervals(res)

    def compose(self, other: "IndexMap") -> "IndexMap":
        """Return the composition map (apply self then other).

        ``self`` maps indices from domain ``A`` to ``B`` and ``other`` maps from
        ``B`` to ``C``. The result maps directly from ``A`` to ``C`` while
        preserving gaps that are removed by either map.
        """
        if not self.kept or not other.kept:
            return IndexMap([])

        composed: List[Tuple[int, int, int, int]] = []

        i = j = 0
        while i < len(self.kept) and j < len(other.kept):
            a_in_s, a_in_e, a_out_s, a_out_e = self.kept[i]
            b_in_s, b_in_e, b_out_s, b_out_e = other.kept[j]

            # Advance whichever span finishes before the other starts.
            if a_out_e < b_in_s:
                i += 1
                continue
            if b_in_e < a_out_s:
                j += 1
                continue

            inter_start = max(a_out_s, b_in_s)
            inter_end = min(a_out_e, b_in_e)

            if inter_start <= inter_end:
                # Map back to domain A.
                offset_in = inter_start - a_out_s
                new_in_s = a_in_s + offset_in
                new_in_e = new_in_s + (inter_end - inter_start)

                # Map forward to domain C.
                offset_out = inter_start - b_in_s
                new_out_s = b_out_s + offset_out
                new_out_e = new_out_s + (inter_end - inter_start)

                composed.append((new_in_s, new_in_e, new_out_s, new_out_e))

            # Move to the next span that still has unmapped samples.
            if a_out_e <= inter_end:
                i += 1
            if b_in_e <= inter_end:
                j += 1

        if not composed:
            return IndexMap([])

        # Merge contiguous spans where both input and output ranges are adjacent.
        composed.sort(key=lambda t: (t[0], t[2]))
        merged: List[Tuple[int, int, int, int]] = []
        for seg in composed:
            if not merged:
                merged.append(seg)
                continue
            pi_s, pi_e, po_s, po_e = merged[-1]
            ci_s, ci_e, co_s, co_e = seg
            if pi_e + 1 == ci_s and po_e + 1 == co_s:
                merged[-1] = (pi_s, ci_e, po_s, co_e)
            else:
                merged.append(seg)

        return IndexMap(merged)
