#!/usr/bin/env python3
"""
Reproduce a Table-3-style benchmark for the article method on S+R request sequences.

Interpretation used here:
- one replication = one random pair of ordered storage/retrieval sequences (S, R)
- for that fixed (S, R) instance, all admissible merges are enumerated
- the article 3C2 method is evaluated on every admissible merge
- the minimum 3C2 makespan over those merges is retained for that replication

The benchmark reports, for each priority rule / block size / storage percentage:
- mean makespan over replications
- standard deviation over replications

Outputs:
- CSV summary
- one LaTeX table in the style of the article's Table 3, restricted to 3C2
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import comb
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from article_heuristic import (
    ARTICLE_BLOCK_SIZES,
    ARTICLE_PRIORITY_RULES,
    ARTICLE_STORAGE_PERCENTAGES,
    ArticleProblem,
    PriorityRule,
    Request,
    generate_random_problem,
    solve_3c2,
)


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"


@dataclass(frozen=True)
class CellResult:
    storage_count: int
    retrieval_count: int
    merge_count: int
    mean_makespan: float
    std_makespan: float


ResultKey = Tuple[PriorityRule, int, float]


def _sample_stdev(values: Sequence[float]) -> float:
    return stdev(values) if len(values) >= 2 else 0.0


def _normalize_percentage(value: float) -> float:
    return value / 100.0 if value > 1.0 else value


def _with_merged_sequence(problem: ArticleProblem, merged_sequence: Sequence[Request]) -> ArticleProblem:
    return ArticleProblem(
        top_floor=problem.top_floor,
        pickup_time=problem.pickup_time,
        deposit_time=problem.deposit_time,
        storages=problem.storages,
        retrievals=problem.retrievals,
        merged_sequence=tuple(merged_sequence),
    )


def _enumerate_admissible_merges(
    storages: Sequence[Request],
    retrievals: Sequence[Request],
) -> Iterator[Tuple[Request, ...]]:
    prefix: List[Request] = []

    def rec(i_s: int, i_r: int) -> Iterator[Tuple[Request, ...]]:
        if i_s == len(storages) and i_r == len(retrievals):
            yield tuple(prefix)
            return
        if i_s < len(storages):
            prefix.append(storages[i_s])
            yield from rec(i_s + 1, i_r)
            prefix.pop()
        if i_r < len(retrievals):
            prefix.append(retrievals[i_r])
            yield from rec(i_s, i_r + 1)
            prefix.pop()

    yield from rec(0, 0)


def solve_article_method_on_sr_sequences(
    base_problem: ArticleProblem,
    priority_rule: PriorityRule,
) -> float:
    storages = base_problem.storage_requests()
    retrievals = base_problem.retrieval_requests()
    best_cost: Optional[float] = None

    for merged_sequence in _enumerate_admissible_merges(storages, retrievals):
        merged_problem = _with_merged_sequence(base_problem, merged_sequence)
        value = solve_3c2(merged_problem, priority_rule).makespan
        if best_cost is None or value < best_cost:
            best_cost = value

    if best_cost is None:
        raise RuntimeError("No admissible merge found")
    return best_cost


def _replication_seed(
    base_seed: int,
    priority_idx: int,
    block_idx: int,
    percent_idx: int,
    rep: int,
) -> int:
    return base_seed + priority_idx * 100_000_000 + block_idx * 1_000_000 + percent_idx * 10_000 + rep


def write_csv(
    results: Dict[ResultKey, CellResult],
    replications: int,
    output_path: Path,
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "priority_rule",
            "block_size",
            "storage_percentage",
            "storage_count",
            "retrieval_count",
            "merge_count",
            "replications",
            "mean_makespan",
            "std_makespan",
        ])
        for priority_rule in ARTICLE_PRIORITY_RULES:
            for block_size in ARTICLE_BLOCK_SIZES:
                for storage_percentage in ARTICLE_STORAGE_PERCENTAGES:
                    row = results.get((priority_rule, block_size, storage_percentage))
                    if row is None:
                        continue
                    writer.writerow([
                        priority_rule,
                        block_size,
                        storage_percentage,
                        row.storage_count,
                        row.retrieval_count,
                        row.merge_count,
                        replications,
                        f"{row.mean_makespan:.6f}",
                        f"{row.std_makespan:.6f}",
                    ])


def _latex_cell(results: Dict[ResultKey, CellResult], key: ResultKey) -> str:
    row = results.get(key)
    if row is None:
        return "--"
    return f"{row.mean_makespan:.2f} {row.std_makespan:.2f}"


def write_latex_table(
    results: Dict[ResultKey, CellResult],
    replications: int,
    output_path: Path,
) -> None:
    row_end = chr(92) * 2
    lines: List[str] = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Average makespan for varying priority rules, proportion of storages, and block sizes. Each entry reports mean and standard deviation over "
        + str(replications)
        + r" independent random $(S,R)$ instances. For each replication, all admissible merges are enumerated and the minimum 3C2 makespan is retained. Storage counts are generated as $s=\lfloor pb\rfloor$ and $r=b-s$.}"
    )
    lines.append(r"\begin{tabular}{llccc}")
    lines.append(r"\hline")
    lines.append(r"Priority rules & Block size & \multicolumn{3}{c}{3C2} " + row_end)
    lines.append(r"\cline{3-5}")
    lines.append(r" & & \multicolumn{3}{c}{Proportion storages} " + row_end)
    lines.append(r"\cline{3-5}")
    lines.append(r" & & 25\%s & 50\%s & 75\%s " + row_end)
    lines.append(r"\hline")

    priority_labels = {
        "L1": "Priority L1",
        "L2": "Priority L2",
        "LONGEST": "Priority longest",
    }

    for priority_rule in ARTICLE_PRIORITY_RULES:
        first_row = True
        for block_size in ARTICLE_BLOCK_SIZES:
            cells = [
                _latex_cell(results, (priority_rule, block_size, p))
                for p in ARTICLE_STORAGE_PERCENTAGES
            ]
            label = priority_labels[priority_rule] if first_row else ""
            first_row = False
            lines.append(
                f"{label} & {block_size} & {cells[0]} & {cells[1]} & {cells[2]} " + row_end
            )
        if priority_rule != ARTICLE_PRIORITY_RULES[-1]:
            lines.append(r"\hline")

    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\label{tab:article_sr_sequences_3c2}")
    lines.append(r"\end{table}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary(results: Dict[ResultKey, CellResult], replications: int) -> None:
    print()
    print(f"Article method on S+R request sequences, 3C2, {replications} replications per cell")
    print()
    for priority_rule in ARTICLE_PRIORITY_RULES:
        print(priority_rule)
        for block_size in ARTICLE_BLOCK_SIZES:
            parts: List[str] = []
            for storage_percentage in ARTICLE_STORAGE_PERCENTAGES:
                row = results[(priority_rule, block_size, storage_percentage)]
                parts.append(
                    f"p={int(storage_percentage * 100):>2}%: {row.mean_makespan:.2f} ({row.std_makespan:.2f})"
                )
            print(f"  b={block_size}: " + " | ".join(parts))
        print()


def run_benchmark(
    replications: int = 100,
    top_floor: int = 20,
    base_seed: int = 0,
    verbose: bool = True,
    checkpoint_csv: Optional[Path] = None,
    checkpoint_tex: Optional[Path] = None,
) -> Dict[ResultKey, CellResult]:
    results: Dict[ResultKey, CellResult] = {}

    for priority_idx, priority_rule in enumerate(ARTICLE_PRIORITY_RULES):
        for block_idx, block_size in enumerate(ARTICLE_BLOCK_SIZES):
            for percent_idx, storage_percentage in enumerate(ARTICLE_STORAGE_PERCENTAGES):
                values: List[float] = []
                storage_count: Optional[int] = None
                retrieval_count: Optional[int] = None
                merge_count: Optional[int] = None

                for rep in range(replications):
                    seed = _replication_seed(base_seed, priority_idx, block_idx, percent_idx, rep)
                    base_problem = generate_random_problem(
                        block_size=block_size,
                        storage_probability=storage_percentage,
                        seed=seed,
                        top_floor=top_floor,
                    )
                    storage_count = len(base_problem.storages)
                    retrieval_count = len(base_problem.retrievals)
                    merge_count = comb(storage_count + retrieval_count, storage_count)
                    values.append(solve_article_method_on_sr_sequences(base_problem, priority_rule))

                if storage_count is None or retrieval_count is None or merge_count is None:
                    raise RuntimeError("Empty cell encountered in benchmark")

                row = CellResult(
                    storage_count=storage_count,
                    retrieval_count=retrieval_count,
                    merge_count=merge_count,
                    mean_makespan=mean(values),
                    std_makespan=_sample_stdev(values),
                )
                results[(priority_rule, block_size, storage_percentage)] = row

                if verbose:
                    print(
                        f"priority={priority_rule} block={block_size} storage={int(storage_percentage * 100)}% "
                        f"s={row.storage_count} r={row.retrieval_count} merges={row.merge_count} "
                        f"mean={row.mean_makespan:.2f} std={row.std_makespan:.2f}"
                    )

                if checkpoint_csv is not None:
                    write_csv(results, replications, checkpoint_csv)
                if checkpoint_tex is not None:
                    write_latex_table(results, replications, checkpoint_tex)

    return results


def main() -> None:
    replications = 100
    top_floor = 20
    base_seed = 0
    verbose = True

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = RESULTS_DIR / "benchmark_article_sr_sequences_3c2.csv"
    output_tex = RESULTS_DIR / "benchmark_article_sr_sequences_3c2.tex"

    results = run_benchmark(
        replications=replications,
        top_floor=top_floor,
        base_seed=base_seed,
        verbose=verbose,
        checkpoint_csv=output_csv,
        checkpoint_tex=output_tex,
    )

    print_summary(results, replications)
    write_csv(results, replications, output_csv)
    write_latex_table(results, replications, output_tex)

    print()
    print(f"Wrote {output_csv.resolve()}")
    print(f"Wrote {output_tex.resolve()}")


if __name__ == "__main__":
    main()
