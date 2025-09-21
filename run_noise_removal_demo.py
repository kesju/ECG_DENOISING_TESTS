"""Demonstration script for interval removal pipeline and index mapping utilities."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable, Iterable, List, Tuple

import numpy as np

from index_map import IndexMap, normalize_intervals
from steps import (
    remove_gaps,
    remove_motion_artifacts,
    remove_outliers,
    remove_rdropouts,
)

Interval = Tuple[int, int]
RemovalFn = Callable[[np.ndarray, List[Interval]], Tuple[np.ndarray, IndexMap]]


@dataclass
class DemoData:
    ecg_orig: np.ndarray
    gaps_idx: List[Interval]
    out_idx: List[Interval]
    rdp_idx: List[Interval]
    mot_idx: List[Interval]
    test_indexes: np.ndarray
    test_fragments: List[Interval]


def build_demo_data(case_index: int = 0) -> DemoData:
    """Provide deterministic demo data for the requested case index."""

    # Extend this list with new DemoData instances to add more scenarios.
    cases: List[DemoData] = [
        DemoData(
            ecg_orig=np.arange(4000, dtype=int),
            gaps_idx=[(100, 200)],
            out_idx=[(400, 900)],
            rdp_idx=[(1400, 1900)],
            mot_idx=[(1900, 2400)],
            test_indexes=np.array([1, 5, 66]),
            test_fragments=[(2, 6), (50, 60)],
        ),
        DemoData(
            ecg_orig=np.arange(0, 6000, dtype=int),
            gaps_idx=[(0, 20), (250, 400)],
            out_idx=[(800, 950)],
            rdp_idx=[(1500, 1700)],
            mot_idx=[(3000, 3300)],
            test_indexes=np.array([3, 45, 210, 310]),
            test_fragments=[(5, 40), (200, 320)],
        ),
        DemoData(
            ecg_orig=np.linspace(0.0, 1.0, num=2048, dtype=float),
            gaps_idx=[(25, 80)],
            out_idx=[(100, 200), (500, 620)],
            rdp_idx=[(900, 1100)],
            mot_idx=[(1500, 1800)],
            test_indexes=np.array([2, 60, 250]),
            test_fragments=[(10, 70), (240, 300)],
        ),
    ]

    if case_index < 0 or case_index >= len(cases):
        raise ValueError(f"Case index {case_index} out of range (0-{len(cases) - 1}).")

    return cases[case_index]


def identity_map(length: int) -> IndexMap:
    """Construct an identity IndexMap for a sequence of the provided length."""
    if length <= 0:
        return IndexMap.from_kept_ranges([])
    return IndexMap.from_kept_ranges([(0, length - 1)])


def kept_ranges(idx_map: IndexMap) -> List[Interval]:
    """Return the kept ranges from an IndexMap in input index space."""
    return [(s, e) for (s, e, _, _) in idx_map.kept]


def kept_value_ranges(signal: np.ndarray, idx_map: IndexMap) -> List[Tuple[int, int]]:
    """Return representative value ranges for the kept intervals in the input signal."""
    ranges: List[Tuple[int, int]] = []
    for s, e in kept_ranges(idx_map):
        if s > e:
            continue
        ranges.append((int(signal[s]), int(signal[e])))
    return ranges


def format_spans(spans: Iterable[Tuple[int, int]]) -> str:
    """Format index spans for display."""
    formatted = [f"[{s}, {e}]" for (s, e) in spans]
    return ", ".join(formatted) if formatted else "[]"


def print_demo_data(case_index: int = 0) -> None:
    """Pretty print the configured demo data for the given case index."""
    data = build_demo_data(case_index)
    print(f"Demo case #{case_index}")
    print("  ecg_orig length:", len(data.ecg_orig))
    preview_count = min(10, len(data.ecg_orig))
    if preview_count:
        preview = data.ecg_orig[:preview_count]
        tail = data.ecg_orig[-preview_count:]
        print("  ecg_orig preview:", preview, "...", tail)
    print("  gaps_idx:", format_spans(data.gaps_idx))
    print("  out_idx:", format_spans(data.out_idx))
    print("  rdp_idx:", format_spans(data.rdp_idx))
    print("  mot_idx:", format_spans(data.mot_idx))
    print("  test_indexes:", data.test_indexes.tolist())
    print("  test_fragments:", format_spans(data.test_fragments))


def visualize_down_mapping(idx_map: IndexMap) -> None:
    """Print how input spans compress into output spans."""
    if not idx_map.kept:
        print("Mapping (input -> output): []")
        return
    print("Mapping (input -> output):")
    for in_s, in_e, out_s, out_e in idx_map.kept:
        length = in_e - in_s + 1
        print(
            f"  [{in_s}, {in_e}] -> [{out_s}, {out_e}] (len {length})"
        )


def project_samples_back(map_to_original: IndexMap, samples: Iterable[int]) -> List[int]:
    """Project output samples back to original indices using the provided map."""
    projected: List[int] = []
    for sample in samples:
        spans = map_to_original.project_intervals_output_to_input([(sample, sample)])
        projected.append(spans[0][0] if spans else -1)
    return projected


def visualize_up_mapping(step_name: str, map_to_original: IndexMap, output_length: int) -> None:
    """Show how output indices map back up to the original signal."""
    if output_length == 0 or not map_to_original.kept:
        print("Mapping (output -> original): []")
        return

    full_span = map_to_original.project_intervals_output_to_input([(0, output_length - 1)])
    print(f"Mapping (output -> original): {format_spans(full_span)}")

    sample_count = min(6, output_length)
    if sample_count == 0:
        return
    sample_indices = list(range(sample_count))
    projected = project_samples_back(map_to_original, sample_indices)
    pairs = ", ".join(f"{out_idx}->{orig_idx}" for out_idx, orig_idx in zip(sample_indices, projected))
    print(f"Sample trace ({step_name}): {pairs}")


def run_demo(case_index: int = 0) -> None:
    data = build_demo_data(case_index)
    print_demo_data(case_index)
    print()
    steps: List[Tuple[str, List[Interval], RemovalFn]] = [
        ("Remove gaps", data.gaps_idx, remove_gaps),
        ("Remove outliers", data.out_idx, remove_outliers),
        ("Remove R-dropouts", data.rdp_idx, remove_rdropouts),
        ("Remove motion artifacts", data.mot_idx, remove_motion_artifacts),
    ]

    signal = data.ecg_orig
    cumulative_map = identity_map(len(signal))
    projections_to_original: List[Tuple[str, List[Interval]]] = []

    print(f"Using demo case #{case_index}")
    print("Initial signal length:", len(signal))
    print("Initial values preview:", signal[:10], "...", signal[-10:])
    print("Case test indexes:", data.test_indexes.tolist())
    print("Case test fragments:", format_spans(data.test_fragments))
    print()

    for step_name, removed_intervals, remover in steps:
        normalized_removed = normalize_intervals(removed_intervals, len(signal))
        projected = cumulative_map.project_intervals_output_to_input(normalized_removed)
        projections_to_original.append((step_name, projected))

        result, idx_map = remover(signal, removed_intervals)

        print(f"--- {step_name} ---")
        print("Input length:", len(signal))
        print("Removed fragments (input idx):", normalized_removed)
        print("Result length:", len(result))
        print("Kept spans (input idx):", kept_ranges(idx_map))
        print("Kept value ranges (input values):", kept_value_ranges(signal, idx_map))
        print("Removed projected to original idx:", projected if projected else "[]")
        print()
        visualize_down_mapping(idx_map)
        next_cumulative_map = cumulative_map.compose(idx_map)
        print()
        visualize_up_mapping(step_name, next_cumulative_map, len(result))
        if len(result):
            print("Result values preview:", result[:10], "...", result[-10:])
        else:
            print("Result values preview: []")
        print()

        signal = result
        cumulative_map = next_cumulative_map

    print("Final signal length:", len(signal))
    if len(signal):
        print("Final values preview:", signal[:10], "...", signal[-10:])
    print()

    print("Fragments projected to original index space:")
    for step_name, projected in projections_to_original:
        print(f"  {step_name}: {projected if projected else '[]'}")

    # Test projection of sample indices and fragments from the final signal back to ecg_orig.
    print()
    print("Test projections from ecg_no_motions back to ecg_orig:")
    projected_samples = project_samples_back(cumulative_map, data.test_indexes)
    print("  Sample indices:", data.test_indexes.tolist(), "->", projected_samples)

    projected_fragments = cumulative_map.project_intervals_output_to_input(data.test_fragments)
    print(
        "  Fragments:",
        format_spans(data.test_fragments),
        "->",
        format_spans(projected_fragments),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo index mapping pipeline")
    parser.add_argument(
        "--case",
        type=int,
        default=0,
        help="Select predefined demo case index (default: 0)",
    )
    parser.add_argument(
        "--show-case",
        action="store_true",
        help="Print the selected demo case configuration before running",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.show_case:
        print_demo_data(args.case)
        print()
    run_demo(case_index=args.case)
