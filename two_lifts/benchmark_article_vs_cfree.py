#!/usr/bin/env python3
"""
Benchmark the average article makespan over random admissible merges of one fixed
request set against the free-order optimal graph solution on that same request set.

For each block size:
- generate one base instance (fixed storages and retrievals)
- compute C_free once with the whole-block graph solver
- sample N random admissible merged queues preserving the internal S and R orders
- evaluate the article heuristic on each merge and average the makespans

Outputs:
- console table
- CSV summary
- LaTeX table with columns: block size, C_article_bar, C_free, Gain (%)
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Sequence

from article_heuristic import ArticleProblem, PriorityRule, Request, generate_random_problem, solve_3c2
from optimal_graph_heuristic import solve_whole_block_via_graph


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"


@dataclass(frozen=True)
class BenchmarkRow:
    mean_article: float
    std_article: float
    c_free: float
    gain_pct: float


def _normalize_percentage(value: float) -> float:
    return value / 100.0 if value > 1.0 else value


def _safe_gain(reference_mean: float, free_value: float) -> float:
    if abs(reference_mean) < 1e-12:
        return 0.0
    return 100.0 * (reference_mean - free_value) / reference_mean


def _sample_stdev(values: Sequence[float]) -> float:
    return stdev(values) if len(values) >= 2 else 0.0


def _random_admissible_merge(problem: ArticleProblem, seed: int | None = None) -> tuple[Request, ...]:
    rng = random.Random(seed)
    total = problem.request_count
    storage_count = len(problem.storages)
    storage_positions = set(rng.sample(range(total), storage_count))
    storages = list(problem.storage_requests())
    retrievals = list(problem.retrieval_requests())
    i_s = 0
    i_r = 0
    merged: List[Request] = []
    for pos in range(total):
        if pos in storage_positions:
            merged.append(storages[i_s])
            i_s += 1
        else:
            merged.append(retrievals[i_r])
            i_r += 1
    return tuple(merged)


def _with_merged_sequence(problem: ArticleProblem, merged_sequence: Sequence[Request]) -> ArticleProblem:
    return ArticleProblem(
        top_floor=problem.top_floor,
        pickup_time=problem.pickup_time,
        deposit_time=problem.deposit_time,
        storages=problem.storages,
        retrievals=problem.retrievals,
        merged_sequence=tuple(merged_sequence),
    )


def run_benchmark(
    block_sizes: Sequence[int],
    storage_percentage: float,
    num_merges: int = 100,
    top_floor: int = 20,
    base_seed: int = 0,
    priority_rule: PriorityRule = "LONGEST",
    verbose: bool = True,
) -> Dict[int, BenchmarkRow]:
    storage_probability = _normalize_percentage(storage_percentage)
    results: Dict[int, BenchmarkRow] = {}

    for block_index, block_size in enumerate(block_sizes):
        instance_seed = base_seed + block_index * 1_000_000
        base_problem = generate_random_problem(
            block_size=block_size,
            storage_probability=storage_probability,
            seed=instance_seed,
            top_floor=top_floor,
        )
        free_problem = _with_merged_sequence(base_problem, ())
        c_free = float(solve_whole_block_via_graph(free_problem).makespan)

        article_values: List[float] = []
        for merge_idx in range(num_merges):
            merge_seed = instance_seed + 10_000 + merge_idx
            merged_sequence = _random_admissible_merge(base_problem, merge_seed)
            merged_problem = _with_merged_sequence(base_problem, merged_sequence)
            article_values.append(solve_3c2(merged_problem, priority_rule).makespan)

        mean_article = mean(article_values)
        std_article = _sample_stdev(article_values)
        results[block_size] = BenchmarkRow(
            mean_article=mean_article,
            std_article=std_article,
            c_free=c_free,
            gain_pct=_safe_gain(mean_article, c_free),
        )

        if verbose:
            print(
                f"block={block_size} priority={priority_rule} mean_article={mean_article:.2f} ({std_article:.2f}) c_free={c_free:.2f} gain={results[block_size].gain_pct:.2f}%"
            )

    return results


def print_table(results: Dict[int, BenchmarkRow], priority_rule: PriorityRule, num_merges: int) -> None:
    print()
    print(f"Average article makespan over {num_merges} random merges vs C_free ({priority_rule})")
    print()
    header = f"{'Block size':<12} {'C_article_bar (sd)':>22} {'C_free':>12} {'Gain (%)':>10}"
    print(header)
    print("-" * len(header))
    for block_size in sorted(results):
        row = results[block_size]
        article_cell = f"{row.mean_article:.2f} ({row.std_article:.2f})"
        print(f"{block_size:<12} {article_cell:>22} {row.c_free:>12.2f} {row.gain_pct:>10.2f}")


def write_csv(
    results: Dict[int, BenchmarkRow],
    storage_percentage: float,
    num_merges: int,
    priority_rule: PriorityRule,
    output_path: Path,
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "block_size",
            "storage_percentage",
            "num_merges",
            "priority_rule",
            "mean_article",
            "std_article",
            "c_free",
            "gain_pct",
        ])
        for block_size in sorted(results):
            row = results[block_size]
            writer.writerow([
                block_size,
                _normalize_percentage(storage_percentage),
                num_merges,
                priority_rule,
                f"{row.mean_article:.6f}",
                f"{row.std_article:.6f}",
                f"{row.c_free:.6f}",
                f"{row.gain_pct:.6f}",
            ])


def write_latex_table(
    results: Dict[int, BenchmarkRow],
    storage_percentage: float,
    num_merges: int,
    priority_rule: PriorityRule,
    output_path: Path,
) -> None:
    row_end = chr(92) * 2
    lines: List[str] = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Comparison between the average article makespan over "
        + str(num_merges)
        + r" random admissible merges and the free-order graph optimum for one fixed request instance per block size (priority rule "
        + priority_rule
        + r", storage proportion "
        + f"{_normalize_percentage(storage_percentage) * 100:.0f}"
        + r"\%).}"
    )
    lines.append(r"\begin{tabular}{rccc}")
    lines.append(r"\hline")
    lines.append(r"Block size & $\overline{C}_{\mathrm{article}}$ (sd) & $C_{\mathrm{free}}$ & Gain (\%) " + row_end)
    lines.append(r"\hline")
    for block_size in sorted(results):
        row = results[block_size]
        lines.append(
            f"{block_size} & {row.mean_article:.2f} ({row.std_article:.2f}) & {row.c_free:.2f} & {row.gain_pct:.2f} " + row_end
        )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\label{tab:article_vs_cfree}")
    lines.append(r"\end{table}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    block_sizes = [6, 8, 10]
    storage_percentage = 50.0
    num_merges = 100
    top_floor = 20
    base_seed = 0
    priority_rule: PriorityRule = "LONGEST"
    verbose = True

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = RESULTS_DIR / "benchmark_article_vs_cfree.csv"
    output_tex = RESULTS_DIR / "benchmark_article_vs_cfree.tex"

    results = run_benchmark(
        block_sizes=block_sizes,
        storage_percentage=storage_percentage,
        num_merges=num_merges,
        top_floor=top_floor,
        base_seed=base_seed,
        priority_rule=priority_rule,
        verbose=verbose,
    )

    print_table(results, priority_rule, num_merges)
    write_csv(results, storage_percentage, num_merges, priority_rule, output_csv)
    write_latex_table(results, storage_percentage, num_merges, priority_rule, output_tex)

    print()
    print(f"Wrote {output_csv.resolve()}")
    print(f"Wrote {output_tex.resolve()}")


if __name__ == "__main__":
    main()
