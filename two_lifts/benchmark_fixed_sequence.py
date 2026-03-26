#!/usr/bin/env python3
"""
Benchmark article 3C2 against the exact local-state graph solver with a fixed
merged request sequence.

This script uses paired random instances:
- for each replication, the same random merged queue is evaluated by all methods
- storage and retrieval counts are exact, not Bernoulli
- the fixed-sequence graph solver optimizes globally under that same merged
  queue using a local physical-state graph

Outputs:
- console tables
- CSV summary
- LaTeX mean table
- LaTeX improvement table
- LaTeX paired-outcome table
- LaTeX overall summary table
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Sequence

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"

from article_heuristic import generate_random_problem, solve_3c2
from fixed_sequence_graph_optimal import solve_fixed_sequence_via_graph


@dataclass(frozen=True)
class BlockBenchmarkRow:
    mean_article_l1: float
    mean_article_l2: float
    mean_article_longest: float
    mean_optimal: float
    abs_gain_vs_l1: float
    abs_gain_vs_l2: float
    abs_gain_vs_longest: float
    pct_gain_vs_l1: float
    pct_gain_vs_l2: float
    pct_gain_vs_longest: float
    optimal_better_rate_vs_l1: float
    optimal_better_rate_vs_l2: float
    optimal_better_rate_vs_longest: float
    article_better_rate_vs_l1: float
    article_better_rate_vs_l2: float
    article_better_rate_vs_longest: float
    tie_rate_vs_l1: float
    tie_rate_vs_l2: float
    tie_rate_vs_longest: float


@dataclass(frozen=True)
class OverallSummary:
    mean_article_l1: float
    mean_article_l2: float
    mean_article_longest: float
    mean_optimal: float
    pct_gain_vs_l1: float
    pct_gain_vs_l2: float
    pct_gain_vs_longest: float
    optimal_better_rate_vs_l1: float
    optimal_better_rate_vs_l2: float
    optimal_better_rate_vs_longest: float
    article_better_rate_vs_l1: float
    article_better_rate_vs_l2: float
    article_better_rate_vs_longest: float
    tie_rate_vs_l1: float
    tie_rate_vs_l2: float
    tie_rate_vs_longest: float


EPS = 1e-2


def _normalize_percentage(value: float) -> float:
    return value / 100.0 if value > 1.0 else value


def _safe_percent_gain(reference_mean: float, challenger_mean: float) -> float:
    if abs(reference_mean) < EPS:
        return 0.0
    return 100.0 * (reference_mean - challenger_mean) / reference_mean


def _optimal_better_rate(optimal_values: Sequence[float], article_values: Sequence[float]) -> float:
    wins = sum(1 for o, a in zip(optimal_values, article_values) if o < a - EPS)
    return 100.0 * wins / len(optimal_values) if optimal_values else 0.0


def _article_better_rate(optimal_values: Sequence[float], article_values: Sequence[float]) -> float:
    wins = sum(1 for o, a in zip(optimal_values, article_values) if a < o - EPS)
    return 100.0 * wins / len(optimal_values) if optimal_values else 0.0


def _tie_rate(optimal_values: Sequence[float], article_values: Sequence[float]) -> float:
    ties = sum(1 for o, a in zip(optimal_values, article_values) if abs(o - a) <= EPS)
    return 100.0 * ties / len(optimal_values) if optimal_values else 0.0


def run_benchmark(
    block_sizes: Sequence[int],
    storage_percentage: float,
    replications: int = 100,
    top_floor: int = 20,
    base_seed: int = 0,
    verbose: bool = True,
) -> tuple[Dict[int, BlockBenchmarkRow], OverallSummary]:
    storage_probability = _normalize_percentage(storage_percentage)
    results: Dict[int, BlockBenchmarkRow] = {}

    all_article_l1: List[float] = []
    all_article_l2: List[float] = []
    all_article_longest: List[float] = []
    all_optimal: List[float] = []

    for block_index, block_size in enumerate(block_sizes):
        if verbose:
            print(
                f"Running fixed-sequence benchmark for block size {block_size}, storage percentage {storage_probability:.2f}, replications {replications}"
            )

        article_l1: List[float] = []
        article_l2: List[float] = []
        article_longest: List[float] = []
        optimal_values: List[float] = []

        for rep in range(replications):
            seed = base_seed + block_index * 1_000_000 + rep
            problem = generate_random_problem(
                block_size=block_size,
                storage_probability=storage_probability,
                seed=seed,
                top_floor=top_floor,
            )

            value_l1 = solve_3c2(problem, "L1").makespan
            value_l2 = solve_3c2(problem, "L2").makespan
            value_longest = solve_3c2(problem, "LONGEST").makespan
            value_optimal = solve_fixed_sequence_via_graph(problem).makespan

            article_l1.append(value_l1)
            article_l2.append(value_l2)
            article_longest.append(value_longest)
            optimal_values.append(value_optimal)

        mean_l1 = mean(article_l1)
        mean_l2 = mean(article_l2)
        mean_longest = mean(article_longest)
        mean_optimal = mean(optimal_values)

        results[block_size] = BlockBenchmarkRow(
            mean_article_l1=mean_l1,
            mean_article_l2=mean_l2,
            mean_article_longest=mean_longest,
            mean_optimal=mean_optimal,
            abs_gain_vs_l1=mean_l1 - mean_optimal,
            abs_gain_vs_l2=mean_l2 - mean_optimal,
            abs_gain_vs_longest=mean_longest - mean_optimal,
            pct_gain_vs_l1=_safe_percent_gain(mean_l1, mean_optimal),
            pct_gain_vs_l2=_safe_percent_gain(mean_l2, mean_optimal),
            pct_gain_vs_longest=_safe_percent_gain(mean_longest, mean_optimal),
            optimal_better_rate_vs_l1=_optimal_better_rate(optimal_values, article_l1),
            optimal_better_rate_vs_l2=_optimal_better_rate(optimal_values, article_l2),
            optimal_better_rate_vs_longest=_optimal_better_rate(optimal_values, article_longest),
            article_better_rate_vs_l1=_article_better_rate(optimal_values, article_l1),
            article_better_rate_vs_l2=_article_better_rate(optimal_values, article_l2),
            article_better_rate_vs_longest=_article_better_rate(optimal_values, article_longest),
            tie_rate_vs_l1=_tie_rate(optimal_values, article_l1),
            tie_rate_vs_l2=_tie_rate(optimal_values, article_l2),
            tie_rate_vs_longest=_tie_rate(optimal_values, article_longest),
        )

        all_article_l1.extend(article_l1)
        all_article_l2.extend(article_l2)
        all_article_longest.extend(article_longest)
        all_optimal.extend(optimal_values)

    overall = OverallSummary(
        mean_article_l1=mean(all_article_l1),
        mean_article_l2=mean(all_article_l2),
        mean_article_longest=mean(all_article_longest),
        mean_optimal=mean(all_optimal),
        pct_gain_vs_l1=_safe_percent_gain(mean(all_article_l1), mean(all_optimal)),
        pct_gain_vs_l2=_safe_percent_gain(mean(all_article_l2), mean(all_optimal)),
        pct_gain_vs_longest=_safe_percent_gain(mean(all_article_longest), mean(all_optimal)),
        optimal_better_rate_vs_l1=_optimal_better_rate(all_optimal, all_article_l1),
        optimal_better_rate_vs_l2=_optimal_better_rate(all_optimal, all_article_l2),
        optimal_better_rate_vs_longest=_optimal_better_rate(all_optimal, all_article_longest),
        article_better_rate_vs_l1=_article_better_rate(all_optimal, all_article_l1),
        article_better_rate_vs_l2=_article_better_rate(all_optimal, all_article_l2),
        article_better_rate_vs_longest=_article_better_rate(all_optimal, all_article_longest),
        tie_rate_vs_l1=_tie_rate(all_optimal, all_article_l1),
        tie_rate_vs_l2=_tie_rate(all_optimal, all_article_l2),
        tie_rate_vs_longest=_tie_rate(all_optimal, all_article_longest),
    )
    return results, overall


def print_mean_table(results: Dict[int, BlockBenchmarkRow], replications: int, storage_percentage: float) -> None:
    print()
    print(f"Mean makespan over {replications} paired random queues")
    print(f"Storage percentage: {_normalize_percentage(storage_percentage) * 100:.0f}%")
    print()
    header = f"{'Block':<6} {'3C2-L1':>10} {'3C2-L2':>10} {'3C2-Longest':>14} {'Fixed-opt':>10}"
    print(header)
    print("-" * len(header))
    for block_size in sorted(results):
        row = results[block_size]
        print(
            f"{block_size:<6} {row.mean_article_l1:>10.2f} {row.mean_article_l2:>10.2f} "
            f"{row.mean_article_longest:>14.2f} {row.mean_optimal:>10.2f}"
        )


def print_improvement_table(results: Dict[int, BlockBenchmarkRow]) -> None:
    print()
    print("Improvement of fixed-sequence optimal graph over article 3C2")
    print()
    header = f"{'Block':<6} {'Gain L1 %':>10} {'Gain L2 %':>10} {'Gain Long %':>12}"
    print(header)
    print("-" * len(header))
    for block_size in sorted(results):
        row = results[block_size]
        print(
            f"{block_size:<6} {row.pct_gain_vs_l1:>10.2f} {row.pct_gain_vs_l2:>10.2f} {row.pct_gain_vs_longest:>12.2f}"
        )


def print_outcome_table(results: Dict[int, BlockBenchmarkRow], priority_label: str) -> None:
    print()
    print(f"Paired outcome rates against 3C2-{priority_label}")
    print()
    header = f"{'Block':<6} {'Optimal better %':>16} {'Article better %':>17} {'Tie %':>10}"
    print(header)
    print("-" * len(header))
    for block_size in sorted(results):
        row = results[block_size]
        if priority_label == "L1":
            optimal_rate = row.optimal_better_rate_vs_l1
            article_rate = row.article_better_rate_vs_l1
            tie_rate = row.tie_rate_vs_l1
        elif priority_label == "L2":
            optimal_rate = row.optimal_better_rate_vs_l2
            article_rate = row.article_better_rate_vs_l2
            tie_rate = row.tie_rate_vs_l2
        else:
            optimal_rate = row.optimal_better_rate_vs_longest
            article_rate = row.article_better_rate_vs_longest
            tie_rate = row.tie_rate_vs_longest

        print(f"{block_size:<6} {optimal_rate:>16.2f} {article_rate:>17.2f} {tie_rate:>10.2f}")



def print_overall_summary(overall: OverallSummary) -> None:
    print()
    print("Overall summary")
    print(
        f"Against 3C2-LONGEST, the fixed-sequence optimal graph improves the overall mean makespan by {overall.pct_gain_vs_longest:.2f}%"
    )
    print(
        f"Overall means: 3C2-L1={overall.mean_article_l1:.2f}, 3C2-L2={overall.mean_article_l2:.2f}, "
        f"3C2-LONGEST={overall.mean_article_longest:.2f}, Fixed-opt={overall.mean_optimal:.2f}"
    )
    print(
        f"Overall paired outcomes vs L1: optimal better={overall.optimal_better_rate_vs_l1:.2f}%, "
        f"article better={overall.article_better_rate_vs_l1:.2f}%, tie={overall.tie_rate_vs_l1:.2f}%"
    )
    print(
        f"Overall paired outcomes vs L2: optimal better={overall.optimal_better_rate_vs_l2:.2f}%, "
        f"article better={overall.article_better_rate_vs_l2:.2f}%, tie={overall.tie_rate_vs_l2:.2f}%"
    )
    print(
        f"Overall paired outcomes vs LONGEST: optimal better={overall.optimal_better_rate_vs_longest:.2f}%, "
        f"article better={overall.article_better_rate_vs_longest:.2f}%, tie={overall.tie_rate_vs_longest:.2f}%"
    )



def write_csv(
    results: Dict[int, BlockBenchmarkRow],
    overall: OverallSummary,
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
                "mean_article_l1",
                "mean_article_l2",
                "mean_article_longest",
                "mean_fixed_sequence_optimal",
                "abs_gain_vs_l1",
                "abs_gain_vs_l2",
                "abs_gain_vs_longest",
                "pct_gain_vs_l1",
                "pct_gain_vs_l2",
                "pct_gain_vs_longest",
                "optimal_better_rate_vs_l1",
                "optimal_better_rate_vs_l2",
                "optimal_better_rate_vs_longest",
                "article_better_rate_vs_l1",
                "article_better_rate_vs_l2",
                "article_better_rate_vs_longest",
                "tie_rate_vs_l1",
                "tie_rate_vs_l2",
                "tie_rate_vs_longest",
            ]
        )
        for block_size in sorted(results):
            row = results[block_size]
            writer.writerow(
                [
                    block_size,
                    replications,
                    _normalize_percentage(storage_percentage),
                    f"{row.mean_article_l1:.6f}",
                    f"{row.mean_article_l2:.6f}",
                    f"{row.mean_article_longest:.6f}",
                    f"{row.mean_optimal:.6f}",
                    f"{row.abs_gain_vs_l1:.6f}",
                    f"{row.abs_gain_vs_l2:.6f}",
                    f"{row.abs_gain_vs_longest:.6f}",
                    f"{row.pct_gain_vs_l1:.6f}",
                    f"{row.pct_gain_vs_l2:.6f}",
                    f"{row.pct_gain_vs_longest:.6f}",
                    f"{row.optimal_better_rate_vs_l1:.6f}",
                    f"{row.optimal_better_rate_vs_l2:.6f}",
                    f"{row.optimal_better_rate_vs_longest:.6f}",
                    f"{row.article_better_rate_vs_l1:.6f}",
                    f"{row.article_better_rate_vs_l2:.6f}",
                    f"{row.article_better_rate_vs_longest:.6f}",
                    f"{row.tie_rate_vs_l1:.6f}",
                    f"{row.tie_rate_vs_l2:.6f}",
                    f"{row.tie_rate_vs_longest:.6f}",
                ]
            )
        writer.writerow([])
        writer.writerow(
            [
                "OVERALL",
                replications,
                _normalize_percentage(storage_percentage),
                f"{overall.mean_article_l1:.6f}",
                f"{overall.mean_article_l2:.6f}",
                f"{overall.mean_article_longest:.6f}",
                f"{overall.mean_optimal:.6f}",
                "",
                "",
                "",
                f"{overall.pct_gain_vs_l1:.6f}",
                f"{overall.pct_gain_vs_l2:.6f}",
                f"{overall.pct_gain_vs_longest:.6f}",
                f"{overall.optimal_better_rate_vs_l1:.6f}",
                f"{overall.optimal_better_rate_vs_l2:.6f}",
                f"{overall.optimal_better_rate_vs_longest:.6f}",
                f"{overall.article_better_rate_vs_l1:.6f}",
                f"{overall.article_better_rate_vs_l2:.6f}",
                f"{overall.article_better_rate_vs_longest:.6f}",
                f"{overall.tie_rate_vs_l1:.6f}",
                f"{overall.tie_rate_vs_l2:.6f}",
                f"{overall.tie_rate_vs_longest:.6f}",
            ]
        )


def write_latex_mean_table(
    results: Dict[int, BlockBenchmarkRow],
    replications: int,
    storage_percentage: float,
    output_path: Path,
) -> None:
    row_end = chr(92) * 2
    lines: List[str] = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Mean makespan over "
        + str(replications)
        + r" paired random queues with "
        + f"{_normalize_percentage(storage_percentage) * 100:.0f}"
        + r"\% storages.}"
    )
    lines.append(r"\begin{tabular}{rcccc}")
    lines.append(r"\hline")
    lines.append(r"Block size & 3C2-L1 & 3C2-L2 & 3C2-Longest & Fixed-sequence optimal graph " + row_end)
    lines.append(r"\hline")
    for block_size in sorted(results):
        row = results[block_size]
        lines.append(
            f"{block_size} & {row.mean_article_l1:.2f} & {row.mean_article_l2:.2f} & {row.mean_article_longest:.2f} & {row.mean_optimal:.2f} " + row_end
        )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\label{tab:benchmark_fixed_sequence_means}")
    lines.append(r"\end{table}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_improvement_table(results: Dict[int, BlockBenchmarkRow], output_path: Path) -> None:
    row_end = chr(92) * 2
    lines: List[str] = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{Relative improvement of the fixed-sequence optimal graph over article 3C2.}")
    lines.append(r"\begin{tabular}{rccc}")
    lines.append(r"\hline")
    lines.append(r"Block size & Gain vs L1 (\%) & Gain vs L2 (\%) & Gain vs Longest (\%) " + row_end)
    lines.append(r"\hline")
    for block_size in sorted(results):
        row = results[block_size]
        lines.append(
            f"{block_size} & {row.pct_gain_vs_l1:.2f} & {row.pct_gain_vs_l2:.2f} & {row.pct_gain_vs_longest:.2f} " + row_end
        )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\label{tab:benchmark_fixed_sequence_improvements}")
    lines.append(r"\end{table}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_outcome_table(results: Dict[int, BlockBenchmarkRow], output_path: Path) -> None:
    row_end = chr(92) * 2
    lines: List[str] = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{Paired outcome rates between the fixed-sequence optimal graph and article 3C2.}")
    lines.append(r"\begin{tabular}{rccc}")
    lines.append(r"\hline")
    lines.append(r"\multicolumn{4}{c}{Against 3C2-L1} " + row_end)
    lines.append(r"Block size & Optimal better (\%) & Article better (\%) & Tie (\%) " + row_end)
    lines.append(r"\hline")
    for block_size in sorted(results):
        row = results[block_size]
        lines.append(
            f"{block_size} & {row.optimal_better_rate_vs_l1:.2f} & {row.article_better_rate_vs_l1:.2f} & {row.tie_rate_vs_l1:.2f} " + row_end
        )
    lines.append(r"\hline")
    lines.append(r"\multicolumn{4}{c}{Against 3C2-L2} " + row_end)
    lines.append(r"Block size & Optimal better (\%) & Article better (\%) & Tie (\%) " + row_end)
    lines.append(r"\hline")
    for block_size in sorted(results):
        row = results[block_size]
        lines.append(
            f"{block_size} & {row.optimal_better_rate_vs_l2:.2f} & {row.article_better_rate_vs_l2:.2f} & {row.tie_rate_vs_l2:.2f} " + row_end
        )
    lines.append(r"\hline")
    lines.append(r"\multicolumn{4}{c}{Against 3C2-Longest} " + row_end)
    lines.append(r"Block size & Optimal better (\%) & Article better (\%) & Tie (\%) " + row_end)
    lines.append(r"\hline")
    for block_size in sorted(results):
        row = results[block_size]
        lines.append(
            f"{block_size} & {row.optimal_better_rate_vs_longest:.2f} & {row.article_better_rate_vs_longest:.2f} & {row.tie_rate_vs_longest:.2f} " + row_end
        )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\label{tab:benchmark_fixed_sequence_outcomes}")
    lines.append(r"\end{table}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_overall_summary(overall: OverallSummary, output_path: Path) -> None:
    row_end = chr(92) * 2
    lines: List[str] = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{Overall benchmark summary pooled across all tested block sizes.}")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\hline")
    lines.append(r"Comparison & Improvement (\%) & Optimal better (\%) & Article better (\%) & Tie (\%) " + row_end)
    lines.append(r"\hline")
    lines.append(
        f"Fixed-opt vs 3C2-L1 & {overall.pct_gain_vs_l1:.2f} & {overall.optimal_better_rate_vs_l1:.2f} & {overall.article_better_rate_vs_l1:.2f} & {overall.tie_rate_vs_l1:.2f} " + row_end
    )
    lines.append(
        f"Fixed-opt vs 3C2-L2 & {overall.pct_gain_vs_l2:.2f} & {overall.optimal_better_rate_vs_l2:.2f} & {overall.article_better_rate_vs_l2:.2f} & {overall.tie_rate_vs_l2:.2f} " + row_end
    )
    lines.append(
        f"Fixed-opt vs 3C2-Longest & {overall.pct_gain_vs_longest:.2f} & {overall.optimal_better_rate_vs_longest:.2f} & {overall.article_better_rate_vs_longest:.2f} & {overall.tie_rate_vs_longest:.2f} " + row_end
    )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\label{tab:benchmark_fixed_sequence_overall}")
    lines.append(r"\end{table}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # User parameters: edit these directly.
    block_sizes = [24, 48]
    storage_percentage = 50.0
    replications = 100
    top_floor = 20
    base_seed = 0
    verbose = True

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_csv = RESULTS_DIR / "benchmark_fixed_sequence_results.csv"
    output_mean_tex = RESULTS_DIR / "benchmark_fixed_sequence_means.tex"
    output_improvement_tex = RESULTS_DIR / "benchmark_fixed_sequence_improvements.tex"
    output_outcome_tex = RESULTS_DIR / "benchmark_fixed_sequence_outcomes.tex"
    output_overall_tex = RESULTS_DIR / "benchmark_fixed_sequence_overall.tex"

    results, overall = run_benchmark(
        block_sizes=block_sizes,
        storage_percentage=storage_percentage,
        replications=replications,
        top_floor=top_floor,
        base_seed=base_seed,
        verbose=verbose,
    )

    print_mean_table(results, replications, storage_percentage)
    print_improvement_table(results)
    print_outcome_table(results, "L1")
    print_outcome_table(results, "L2")
    print_outcome_table(results, "LONGEST")
    print_overall_summary(overall)

    write_csv(results, overall, replications, storage_percentage, output_csv)
    write_latex_mean_table(results, replications, storage_percentage, output_mean_tex)
    write_latex_improvement_table(results, output_improvement_tex)
    write_latex_outcome_table(results, output_outcome_tex)
    write_latex_overall_summary(overall, output_overall_tex)

    print()
    print(f"Wrote {output_csv.resolve()}")
    print(f"Wrote {output_mean_tex.resolve()}")
    print(f"Wrote {output_improvement_tex.resolve()}")
    print(f"Wrote {output_outcome_tex.resolve()}")
    print(f"Wrote {output_overall_tex.resolve()}")


if __name__ == "__main__":
    main()
