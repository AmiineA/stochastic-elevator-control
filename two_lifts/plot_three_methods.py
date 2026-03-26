#!/usr/bin/env python3
"""
Simple matplotlib wrapper to compare the three methods as a function of block size.

For each block size, the script generates a number of random blocks and computes:
- mean makespan of article 3C2 under priority L1
- mean makespan of article 3C2 under priority L2
- mean makespan of article 3C2 under priority LONGEST
- mean makespan of the graph-for-conflict-only heuristic
- mean makespan of the optimal graph method

The same random block is used for all methods within a replication.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Sequence

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from graph_for_conflict_only_heuristic import solve_3c2_with_graph_conflict
from optimal_graph_heuristic import solve_whole_block_via_graph
from article_heuristic import generate_random_problem, solve_3c2


@dataclass(frozen=True)
class BlockSizeMeans:
    mean_3c2_l1: float
    mean_3c2_l2: float
    mean_3c2_longest: float
    mean_graph_conflict: float
    mean_optimal_graph: float


def _normalize_percentage(value: float) -> float:
    return value / 100.0 if value > 1.0 else value


def compute_means_by_block_size(
    block_sizes: Sequence[int],
    storage_percentage: float,
    replications: int = 300,
    top_floor: int = 20,
    base_seed: int = 0,
    verbose: bool = True,
) -> Dict[int, BlockSizeMeans]:
    results: Dict[int, BlockSizeMeans] = {}
    storage_probability = _normalize_percentage(storage_percentage)

    for block_index, block_size in enumerate(block_sizes):
        if verbose:
            print(
                f"Computing block size {block_size} with storage percentage {storage_probability:.2f} over {replications} random queues"
            )

        values_3c2_l1: List[float] = []
        values_3c2_l2: List[float] = []
        values_3c2_longest: List[float] = []
        values_graph_conflict: List[float] = []
        values_optimal_graph: List[float] = []

        for rep in range(replications):
            seed = base_seed + block_index * 100_000 + rep
            problem = generate_random_problem(
                block_size=block_size,
                storage_probability=storage_probability,
                seed=seed,
                top_floor=top_floor,
            )

            values_3c2_l1.append(solve_3c2(problem, "L1").makespan)
            values_3c2_l2.append(solve_3c2(problem, "L2").makespan)
            values_3c2_longest.append(solve_3c2(problem, "LONGEST").makespan)
            values_graph_conflict.append(solve_3c2_with_graph_conflict(problem).makespan)
            values_optimal_graph.append(float(solve_whole_block_via_graph(problem).makespan))

        results[block_size] = BlockSizeMeans(
            mean_3c2_l1=mean(values_3c2_l1),
            mean_3c2_l2=mean(values_3c2_l2),
            mean_3c2_longest=mean(values_3c2_longest),
            mean_graph_conflict=mean(values_graph_conflict),
            mean_optimal_graph=mean(values_optimal_graph),
        )

    return results


def print_results_table(results: Dict[int, BlockSizeMeans], replications: int, storage_percentage: float) -> None:
    print()
    print(f"Average makespan over {replications} random queues")
    print(f"Storage percentage: {_normalize_percentage(storage_percentage) * 100:.0f}%")
    print()
    header = (
        f"{'Block':<6} {'3C2-L1':>10} {'3C2-L2':>10} {'3C2-Longest':>14} "
        f"{'GraphConflict':>15} {'OptimalGraph':>14}"
    )
    print(header)
    print("-" * len(header))
    for block_size in sorted(results):
        row = results[block_size]
        print(
            f"{block_size:<6} {row.mean_3c2_l1:>10.2f} {row.mean_3c2_l2:>10.2f} {row.mean_3c2_longest:>14.2f} "
            f"{row.mean_graph_conflict:>15.2f} {row.mean_optimal_graph:>14.2f}"
        )


def write_results_csv(
    results: Dict[int, BlockSizeMeans],
    replications: int,
    storage_percentage: float,
    output_path: Path,
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "block_size",
                "replications",
                "storage_percentage",
                "mean_3c2_l1",
                "mean_3c2_l2",
                "mean_3c2_longest",
                "mean_graph_conflict",
                "mean_optimal_graph",
            ]
        )
        for block_size in sorted(results):
            row = results[block_size]
            writer.writerow(
                [
                    block_size,
                    replications,
                    _normalize_percentage(storage_percentage),
                    f"{row.mean_3c2_l1:.6f}",
                    f"{row.mean_3c2_l2:.6f}",
                    f"{row.mean_3c2_longest:.6f}",
                    f"{row.mean_graph_conflict:.6f}",
                    f"{row.mean_optimal_graph:.6f}",
                ]
            )


def plot_results(
    results: Dict[int, BlockSizeMeans],
    replications: int,
    storage_percentage: float,
    output_path: Path,
) -> None:
    block_sizes = sorted(results)
    y_3c2_l1 = [results[b].mean_3c2_l1 for b in block_sizes]
    y_3c2_l2 = [results[b].mean_3c2_l2 for b in block_sizes]
    y_3c2_longest = [results[b].mean_3c2_longest for b in block_sizes]
    y_graph_conflict = [results[b].mean_graph_conflict for b in block_sizes]
    y_optimal_graph = [results[b].mean_optimal_graph for b in block_sizes]

    color_3c2 = "#1f77b4"
    color_graph_conflict = "#d95f02"
    color_optimal = "#2ca02c"

    fig, ax = plt.subplots(figsize=(10.5, 6.5), facecolor="#f2f2f2")
    ax.set_facecolor("white")

    ax.plot(block_sizes, y_3c2_l1, color=color_3c2, linestyle="-", marker="o", linewidth=2.2, markersize=6)
    ax.plot(block_sizes, y_3c2_l2, color=color_3c2, linestyle="--", marker="s", linewidth=2.0, markersize=5, alpha=0.85)
    ax.plot(block_sizes, y_3c2_longest, color=color_3c2, linestyle=":", marker="^", linewidth=2.0, markersize=6, alpha=0.7)
    ax.plot(block_sizes, y_graph_conflict, color=color_graph_conflict, linestyle="-", marker="D", linewidth=2.2, markersize=5)
    ax.plot(block_sizes, y_optimal_graph, color=color_optimal, linestyle="-", marker="P", linewidth=2.2, markersize=6)

    ax.set_title("Makespan vs Block Size", fontsize=16, fontweight="bold")
    ax.set_xlabel("Block size", fontsize=12)
    ax.set_ylabel("Average makespan", fontsize=12)
    ax.set_xticks(block_sizes)
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.8)

    method_handles = [
        Line2D([0], [0], color=color_3c2, linewidth=2.2, label="3C2"),
        Line2D([0], [0], color=color_graph_conflict, linewidth=2.2, label="Graph conflict only"),
        Line2D([0], [0], color=color_optimal, linewidth=2.2, label="Optimal graph"),
    ]
    priority_handles = [
        Line2D([0], [0], color="#444444", linestyle="-", marker="o", linewidth=2.0, label="L1"),
        Line2D([0], [0], color="#444444", linestyle="--", marker="s", linewidth=2.0, label="L2"),
        Line2D([0], [0], color="#444444", linestyle=":", marker="^", linewidth=2.0, label="Longest"),
    ]

    legend_methods = ax.legend(
        handles=method_handles,
        title="Method",
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#333333",
    )
    ax.add_artist(legend_methods)
    ax.legend(
        handles=priority_handles,
        title="3C2 priority",
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#333333",
    )

    subtitle = (
        f"Storage percentage = {_normalize_percentage(storage_percentage) * 100:.0f}%, "
        f"{replications} random queues per block size"
    )
    fig.text(0.5, 0.92, subtitle, ha="center", fontsize=11)
    fig.tight_layout(rect=(0.02, 0.04, 0.98, 0.90))
    fig.savefig(output_path, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    # User parameters: edit these directly.
    block_sizes = [6, 8, 10]
    storage_percentage = 50.0
    replications = 100
    top_floor = 20
    base_seed = 0
    verbose = True

    write_csv = True
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_png = RESULTS_DIR / "methods_vs_block_size.png"
    output_csv = RESULTS_DIR / "methods_vs_block_size.csv"

    results = compute_means_by_block_size(
        block_sizes=block_sizes,
        storage_percentage=storage_percentage,
        replications=replications,
        top_floor=top_floor,
        base_seed=base_seed,
        verbose=verbose,
    )
    print_results_table(results, replications, storage_percentage)

    if write_csv:
        write_results_csv(results, replications, storage_percentage, output_csv)
        print(f"Wrote {output_csv}")

    plot_results(results, replications, storage_percentage, output_png)
    print(f"Wrote {output_png}")


if __name__ == "__main__":
    main()
