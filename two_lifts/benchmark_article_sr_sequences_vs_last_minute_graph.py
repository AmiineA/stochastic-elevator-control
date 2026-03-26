#!/usr/bin/env python3
"""
Benchmark the article method against the last-minute graph.

Interpretation:
- one replication = one random pair of ordered storage/retrieval sequences (S, R)
- the article value is the minimum 3C2 makespan over all admissible merges
- the last-minute graph optimizes the same combinatorial assignment order only
  at queue-assignment level, without the strong chronology-start constraint

Defaults are reduced for tractability:
- top_floor = 13
- pickup_time = deposit_time = 2
- replications = 50
- block sizes = 6, 8, 10
- storage proportion = 50%
- priority rule = LONGEST on the article side
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import comb
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from article_heuristic import ArticleProblem, PriorityRule, Request, generate_random_problem, solve_3c2
from last_minute_graph import solve_whole_block_via_last_minute_graph


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
EPS = 1e-9


@dataclass(frozen=True)
class ReplicationRow:
    block_size: int
    storage_percentage: float
    priority_rule: PriorityRule
    replication: int
    seed: int
    storage_count: int
    retrieval_count: int
    merge_count: int
    article_makespan: float
    graph_makespan: float
    article_runtime_sec: float
    graph_runtime_sec: float


@dataclass(frozen=True)
class SummaryRow:
    storage_count: int
    retrieval_count: int
    merge_count: int
    replications: int
    mean_article: float
    std_article: float
    mean_graph: float
    std_graph: float
    gain_pct: float
    win_rate_graph: float
    tie_rate: float
    win_rate_article: float
    mean_article_runtime_sec: float
    mean_graph_runtime_sec: float


def _normalize_percentage(value: float) -> float:
    return value / 100.0 if value > 1.0 else value


def _sample_stdev(values: Sequence[float]) -> float:
    return stdev(values) if len(values) >= 2 else 0.0


def _safe_gain(reference_mean: float, graph_mean: float) -> float:
    if abs(reference_mean) < 1e-12:
        return 0.0
    return 100.0 * (reference_mean - graph_mean) / reference_mean


def _replication_seed(base_seed: int, block_idx: int, rep: int) -> int:
    return base_seed + block_idx * 1_000_000 + rep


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


def write_raw_csv(rows: Sequence[ReplicationRow], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "block_size",
            "storage_percentage",
            "priority_rule",
            "replication",
            "seed",
            "storage_count",
            "retrieval_count",
            "merge_count",
            "article_makespan",
            "graph_makespan",
            "article_runtime_sec",
            "graph_runtime_sec",
        ])
        for row in rows:
            writer.writerow([
                row.block_size,
                row.storage_percentage,
                row.priority_rule,
                row.replication,
                row.seed,
                row.storage_count,
                row.retrieval_count,
                row.merge_count,
                f"{row.article_makespan:.6f}",
                f"{row.graph_makespan:.6f}",
                f"{row.article_runtime_sec:.6f}",
                f"{row.graph_runtime_sec:.6f}",
            ])


def summarize(rows: Sequence[ReplicationRow]) -> Dict[int, SummaryRow]:
    grouped: Dict[int, List[ReplicationRow]] = {}
    for row in rows:
        grouped.setdefault(row.block_size, []).append(row)

    summaries: Dict[int, SummaryRow] = {}
    for block_size in sorted(grouped):
        block_rows = grouped[block_size]
        article_values = [row.article_makespan for row in block_rows]
        graph_values = [row.graph_makespan for row in block_rows]
        article_times = [row.article_runtime_sec for row in block_rows]
        graph_times = [row.graph_runtime_sec for row in block_rows]

        wins_graph = sum(1 for a, g in zip(article_values, graph_values) if g < a - EPS)
        wins_article = sum(1 for a, g in zip(article_values, graph_values) if a < g - EPS)
        ties = len(block_rows) - wins_graph - wins_article

        summaries[block_size] = SummaryRow(
            storage_count=block_rows[0].storage_count,
            retrieval_count=block_rows[0].retrieval_count,
            merge_count=block_rows[0].merge_count,
            replications=len(block_rows),
            mean_article=mean(article_values),
            std_article=_sample_stdev(article_values),
            mean_graph=mean(graph_values),
            std_graph=_sample_stdev(graph_values),
            gain_pct=_safe_gain(mean(article_values), mean(graph_values)),
            win_rate_graph=100.0 * wins_graph / len(block_rows),
            tie_rate=100.0 * ties / len(block_rows),
            win_rate_article=100.0 * wins_article / len(block_rows),
            mean_article_runtime_sec=mean(article_times),
            mean_graph_runtime_sec=mean(graph_times),
        )
    return summaries


def write_summary_csv(
    results: Dict[int, SummaryRow],
    storage_percentage: float,
    priority_rule: PriorityRule,
    output_path: Path,
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "block_size",
            "storage_percentage",
            "priority_rule",
            "storage_count",
            "retrieval_count",
            "merge_count",
            "replications",
            "mean_article",
            "std_article",
            "mean_graph",
            "std_graph",
            "gain_pct",
            "win_rate_graph",
            "tie_rate",
            "win_rate_article",
            "mean_article_runtime_sec",
            "mean_graph_runtime_sec",
        ])
        for block_size in sorted(results):
            row = results[block_size]
            writer.writerow([
                block_size,
                storage_percentage,
                priority_rule,
                row.storage_count,
                row.retrieval_count,
                row.merge_count,
                row.replications,
                f"{row.mean_article:.6f}",
                f"{row.std_article:.6f}",
                f"{row.mean_graph:.6f}",
                f"{row.std_graph:.6f}",
                f"{row.gain_pct:.6f}",
                f"{row.win_rate_graph:.6f}",
                f"{row.tie_rate:.6f}",
                f"{row.win_rate_article:.6f}",
                f"{row.mean_article_runtime_sec:.6f}",
                f"{row.mean_graph_runtime_sec:.6f}",
            ])


def write_latex_table(
    results: Dict[int, SummaryRow],
    storage_percentage: float,
    priority_rule: PriorityRule,
    output_path: Path,
) -> None:
    row_end = chr(92) * 2
    lines: List[str] = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Comparison between the article method and the last-minute graph over "
        + str(next(iter(results.values())).replications if results else 0)
        + r" random $(S,R)$ instances per block size, with priority rule "
        + priority_rule
        + r", storage proportion "
        + f"{storage_percentage * 100:.0f}"
        + r"\%, top floor 13, and pickup/deposit times equal to 2.}"
    )
    lines.append(r"\begin{tabular}{ccccccc}")
    lines.append(r"\hline")
    lines.append(r"Block size & $\overline{C}_{\mathrm{article}}$ & $\overline{C}_{\mathrm{LMG}}$ & Gain (\%) & LMG better (\%) & Tie rate (\%) & Article better (\%) " + row_end)
    lines.append(r"\hline")
    for block_size in sorted(results):
        row = results[block_size]
        article_cell = f"{row.mean_article:.2f} ({row.std_article:.2f})"
        graph_cell = f"{row.mean_graph:.2f} ({row.std_graph:.2f})"
        lines.append(
            f"{block_size} & {article_cell} & {graph_cell} & {row.gain_pct:.2f} & {row.win_rate_graph:.2f} & {row.tie_rate:.2f} & {row.win_rate_article:.2f} "
            + row_end
        )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\label{tab:article_vs_last_minute_graph}")
    lines.append(r"\end{table}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary(results: Dict[int, SummaryRow], priority_rule: PriorityRule, storage_percentage: float) -> None:
    print()
    print(
        f"Article method vs last-minute graph, priority={priority_rule}, storage={int(storage_percentage * 100)}%"
    )
    print()
    header = (
        f"{'Block':<8} {'Article mean(sd)':>20} {'LMG mean(sd)':>20} "
        f"{'Gain%':>8} {'LMG win%':>10} {'Tie%':>8} {'Art win%':>10}"
    )
    print(header)
    print("-" * len(header))
    for block_size in sorted(results):
        row = results[block_size]
        print(
            f"{block_size:<8} "
            f"{f'{row.mean_article:.2f} ({row.std_article:.2f})':>20} "
            f"{f'{row.mean_graph:.2f} ({row.std_graph:.2f})':>20} "
            f"{row.gain_pct:>8.2f} {row.win_rate_graph:>10.2f} {row.tie_rate:>8.2f} {row.win_rate_article:>10.2f}"
        )


def run_benchmark(
    block_sizes: Sequence[int],
    storage_percentage: float,
    priority_rule: PriorityRule = "LONGEST",
    replications: int = 50,
    top_floor: int = 13,
    pickup_time: int = 2,
    deposit_time: int = 2,
    base_seed: int = 0,
    verbose: bool = True,
    checkpoint_raw_csv: Optional[Path] = None,
    checkpoint_summary_csv: Optional[Path] = None,
    checkpoint_tex: Optional[Path] = None,
) -> Tuple[List[ReplicationRow], Dict[int, SummaryRow]]:
    storage_probability = _normalize_percentage(storage_percentage)
    raw_rows: List[ReplicationRow] = []

    for block_idx, block_size in enumerate(block_sizes):
        for rep in range(replications):
            seed = _replication_seed(base_seed, block_idx, rep)
            base_problem = generate_random_problem(
                block_size=block_size,
                storage_probability=storage_probability,
                seed=seed,
                top_floor=top_floor,
                pickup_time=pickup_time,
                deposit_time=deposit_time,
            )
            storage_count = len(base_problem.storages)
            retrieval_count = len(base_problem.retrievals)
            merge_count = comb(storage_count + retrieval_count, storage_count)

            article_started = perf_counter()
            article_value = solve_article_method_on_sr_sequences(base_problem, priority_rule)
            article_runtime_sec = perf_counter() - article_started

            graph_problem = ArticleProblem(
                top_floor=base_problem.top_floor,
                pickup_time=base_problem.pickup_time,
                deposit_time=base_problem.deposit_time,
                storages=base_problem.storages,
                retrievals=base_problem.retrievals,
                merged_sequence=(),
            )
            graph_started = perf_counter()
            graph_value = float(solve_whole_block_via_last_minute_graph(graph_problem).makespan)
            graph_runtime_sec = perf_counter() - graph_started

            row = ReplicationRow(
                block_size=block_size,
                storage_percentage=storage_probability,
                priority_rule=priority_rule,
                replication=rep,
                seed=seed,
                storage_count=storage_count,
                retrieval_count=retrieval_count,
                merge_count=merge_count,
                article_makespan=article_value,
                graph_makespan=graph_value,
                article_runtime_sec=article_runtime_sec,
                graph_runtime_sec=graph_runtime_sec,
            )
            raw_rows.append(row)

            if verbose:
                print(
                    f"block={block_size} rep={rep + 1}/{replications} s={storage_count} r={retrieval_count} "
                    f"merges={merge_count} article={article_value:.2f} lmg={graph_value:.2f} "
                    f"gain={_safe_gain(article_value, graph_value):.2f}% "
                    f"t_article={article_runtime_sec:.3f}s t_lmg={graph_runtime_sec:.3f}s"
                )

            if checkpoint_raw_csv is not None:
                write_raw_csv(raw_rows, checkpoint_raw_csv)
            if checkpoint_summary_csv is not None or checkpoint_tex is not None:
                summaries = summarize(raw_rows)
                if checkpoint_summary_csv is not None:
                    write_summary_csv(summaries, storage_probability, priority_rule, checkpoint_summary_csv)
                if checkpoint_tex is not None:
                    write_latex_table(summaries, storage_probability, priority_rule, checkpoint_tex)

    return raw_rows, summarize(raw_rows)


def main() -> None:
    block_sizes = [10]
    storage_percentage = 50.0
    priority_rule: PriorityRule = "LONGEST"
    replications = 3
    top_floor = 13
    pickup_time = 2
    deposit_time = 2
    base_seed = 3
    verbose = True

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_csv = RESULTS_DIR / "benchmark_article_sr_sequences_vs_last_minute_graph_raw.csv"
    summary_csv = RESULTS_DIR / "benchmark_article_sr_sequences_vs_last_minute_graph.csv"
    output_tex = RESULTS_DIR / "benchmark_article_sr_sequences_vs_last_minute_graph.tex"

    raw_rows, summaries = run_benchmark(
        block_sizes=block_sizes,
        storage_percentage=storage_percentage,
        priority_rule=priority_rule,
        replications=replications,
        top_floor=top_floor,
        pickup_time=pickup_time,
        deposit_time=deposit_time,
        base_seed=base_seed,
        verbose=verbose,
        checkpoint_raw_csv=raw_csv,
        checkpoint_summary_csv=summary_csv,
        checkpoint_tex=output_tex,
    )

    write_raw_csv(raw_rows, raw_csv)
    write_summary_csv(summaries, _normalize_percentage(storage_percentage), priority_rule, summary_csv)
    write_latex_table(summaries, _normalize_percentage(storage_percentage), priority_rule, output_tex)
    print_summary(summaries, priority_rule, _normalize_percentage(storage_percentage))

    print()
    print(f"Wrote {raw_csv.resolve()}")
    print(f"Wrote {summary_csv.resolve()}")
    print(f"Wrote {output_tex.resolve()}")


if __name__ == "__main__":
    main()
