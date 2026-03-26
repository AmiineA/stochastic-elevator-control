#!/usr/bin/env python3
"""
Empirical complexity benchmark for exhaustive article vs. C_free.

This script compares the exhaustive article benchmark against the free-order
whole-block graph solver on the same fixed request instance for each block size.
It records empirical runtime and structural counts that are easy to compute.

Outputs:
- CSV with all measured quantities
- one LaTeX table containing the full empirical comparison
"""

from __future__ import annotations

import csv
from collections import deque
from dataclasses import dataclass
from math import comb
from pathlib import Path
from time import perf_counter
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from article_heuristic import (
    ArticleProblem,
    AssignmentEvaluator,
    PriorityRule,
    Request,
    _append_assignments,
    _window_patterns,
    generate_random_problem,
)
from optimal_graph_heuristic import (
    JointAction,
    LiftLoadState,
    WholeBlockState,
    _extract_events,
    _possible_actions_for_lift,
    apply_joint_action,
    is_goal,
    normalize_state,
)


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"


@dataclass(frozen=True)
class ArticleMergeStats:
    makespan: float
    windows: int
    patterns_considered: int
    cost_calls: int
    cache_misses: int


@dataclass(frozen=True)
class ExhaustiveArticleStats:
    best_makespan: float
    merge_count: int
    runtime_sec: float
    windows_total: int
    patterns_total: int
    cost_calls_total: int
    cache_misses_total: int


@dataclass(frozen=True)
class GraphStats:
    makespan: int
    runtime_sec: float
    vertices_discovered: int
    states_expanded: int
    edges_considered: int
    feasible_edges: int
    solution_states: int
    solution_actions: int


@dataclass(frozen=True)
class BenchmarkRow:
    storage_count: int
    retrieval_count: int
    merge_count: int
    article_best_makespan: float
    article_runtime_sec: float
    article_windows_total: int
    article_patterns_total: int
    article_cost_calls_total: int
    article_cache_misses_total: int
    c_free_makespan: float
    c_free_runtime_sec: float
    graph_vertices_discovered: int
    graph_states_expanded: int
    graph_edges_considered: int
    graph_feasible_edges: int
    graph_solution_states: int
    graph_solution_actions: int
    gain_pct: float


class CountingAssignmentEvaluator(AssignmentEvaluator):
    def __init__(self, problem: ArticleProblem, priority_rule: PriorityRule):
        super().__init__(problem, priority_rule)
        self.cost_calls = 0
        self.cache_misses = 0

    def cost(self, queue1: Sequence[Request], queue2: Sequence[Request]) -> float:
        self.cost_calls += 1
        key = (tuple(queue1), tuple(queue2))
        if key not in self.cache:
            self.cache_misses += 1
        return super().cost(queue1, queue2)


def _normalize_percentage(value: float) -> float:
    return value / 100.0 if value > 1.0 else value


def _safe_gain(reference_value: float, free_value: float) -> float:
    if abs(reference_value) < 1e-12:
        return 0.0
    return 100.0 * (reference_value - free_value) / reference_value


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


def solve_3c2_with_stats(problem: ArticleProblem, priority_rule: PriorityRule) -> ArticleMergeStats:
    evaluator = CountingAssignmentEvaluator(problem, priority_rule)
    merged = problem.request_queue()
    queue1: Tuple[Request, ...] = ()
    queue2: Tuple[Request, ...] = ()
    cursor = 0
    windows = 0
    patterns_considered = 0
    lookahead = 3

    while cursor < len(merged):
        windows += 1
        window = merged[cursor : cursor + lookahead]
        commit = min(2, len(window))
        best_pattern: Optional[Tuple[int, ...]] = None
        best_cost: Optional[float] = None

        for pattern in _window_patterns(problem, window):
            patterns_considered += 1
            cand_q1, cand_q2 = _append_assignments(queue1, queue2, window, pattern)
            cost = evaluator.cost(cand_q1, cand_q2)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_pattern = pattern

        if best_pattern is None:
            raise RuntimeError("No feasible 3C2 assignment found for current window")

        queue1, queue2 = _append_assignments(queue1, queue2, window[:commit], best_pattern[:commit])
        cursor += commit

    final_cost = evaluator.cost(queue1, queue2)
    return ArticleMergeStats(
        makespan=final_cost,
        windows=windows,
        patterns_considered=patterns_considered,
        cost_calls=evaluator.cost_calls,
        cache_misses=evaluator.cache_misses,
    )


def solve_article_exhaustive_with_stats(
    base_problem: ArticleProblem,
    priority_rule: PriorityRule,
) -> ExhaustiveArticleStats:
    storages = base_problem.storage_requests()
    retrievals = base_problem.retrieval_requests()
    merge_count = comb(len(storages) + len(retrievals), len(storages))

    best_cost: Optional[float] = None
    windows_total = 0
    patterns_total = 0
    cost_calls_total = 0
    cache_misses_total = 0

    started = perf_counter()
    for merged_sequence in _enumerate_admissible_merges(storages, retrievals):
        merged_problem = _with_merged_sequence(base_problem, merged_sequence)
        stats = solve_3c2_with_stats(merged_problem, priority_rule)
        windows_total += stats.windows
        patterns_total += stats.patterns_considered
        cost_calls_total += stats.cost_calls
        cache_misses_total += stats.cache_misses
        if best_cost is None or stats.makespan < best_cost:
            best_cost = stats.makespan
    runtime_sec = perf_counter() - started

    if best_cost is None:
        raise RuntimeError("No admissible merge found for exhaustive article benchmark")

    return ExhaustiveArticleStats(
        best_makespan=best_cost,
        merge_count=merge_count,
        runtime_sec=runtime_sec,
        windows_total=windows_total,
        patterns_total=patterns_total,
        cost_calls_total=cost_calls_total,
        cache_misses_total=cache_misses_total,
    )


def solve_whole_block_via_graph_with_stats(problem: ArticleProblem) -> GraphStats:
    start_state = normalize_state(
        problem,
        WholeBlockState(
            x1=problem.start_lift1,
            x2=problem.start_lift2,
            next_s=0,
            next_r=0,
            lift1=LiftLoadState(),
            lift2=LiftLoadState(),
        ),
    )

    frontier = deque([start_state])
    visited = {start_state}
    parent: Dict[WholeBlockState, Tuple[Optional[WholeBlockState], Optional[JointAction]]] = {
        start_state: (None, None)
    }
    distance: Dict[WholeBlockState, int] = {start_state: 0}

    states_expanded = 0
    edges_considered = 0
    feasible_edges = 0
    started = perf_counter()

    while frontier:
        state = frontier.popleft()
        states_expanded += 1
        if is_goal(problem, state):
            runtime_sec = perf_counter() - started
            states: List[WholeBlockState] = []
            actions: List[JointAction] = []
            cur: Optional[WholeBlockState] = state
            while cur is not None:
                prev, joint_action = parent[cur]
                states.append(cur)
                if joint_action is not None:
                    actions.append(joint_action)
                cur = prev
            states.reverse()
            actions.reverse()
            _extract_events(problem, states, actions)
            return GraphStats(
                makespan=distance[state],
                runtime_sec=runtime_sec,
                vertices_discovered=len(visited),
                states_expanded=states_expanded,
                edges_considered=edges_considered,
                feasible_edges=feasible_edges,
                solution_states=len(states),
                solution_actions=len(actions),
            )

        actions1 = _possible_actions_for_lift(problem, state.x1, state.lift1, 1, state.next_s, state.next_r)
        actions2 = _possible_actions_for_lift(problem, state.x2, state.lift2, 2, state.next_s, state.next_r)
        for a1 in actions1:
            for a2 in actions2:
                edges_considered += 1
                joint_action = JointAction(a1, a2)
                next_state = apply_joint_action(problem, state, joint_action)
                if next_state is None:
                    continue
                feasible_edges += 1
                if next_state in visited:
                    continue
                visited.add(next_state)
                parent[next_state] = (state, joint_action)
                distance[next_state] = distance[state] + 1
                frontier.append(next_state)

    raise RuntimeError("No feasible whole-block graph solution found")


def run_benchmark(
    block_sizes: Sequence[int],
    storage_percentage: float,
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
        article_stats = solve_article_exhaustive_with_stats(base_problem, priority_rule)
        graph_stats = solve_whole_block_via_graph_with_stats(free_problem)

        row = BenchmarkRow(
            storage_count=len(base_problem.storages),
            retrieval_count=len(base_problem.retrievals),
            merge_count=article_stats.merge_count,
            article_best_makespan=article_stats.best_makespan,
            article_runtime_sec=article_stats.runtime_sec,
            article_windows_total=article_stats.windows_total,
            article_patterns_total=article_stats.patterns_total,
            article_cost_calls_total=article_stats.cost_calls_total,
            article_cache_misses_total=article_stats.cache_misses_total,
            c_free_makespan=float(graph_stats.makespan),
            c_free_runtime_sec=graph_stats.runtime_sec,
            graph_vertices_discovered=graph_stats.vertices_discovered,
            graph_states_expanded=graph_stats.states_expanded,
            graph_edges_considered=graph_stats.edges_considered,
            graph_feasible_edges=graph_stats.feasible_edges,
            graph_solution_states=graph_stats.solution_states,
            graph_solution_actions=graph_stats.solution_actions,
            gain_pct=_safe_gain(article_stats.best_makespan, float(graph_stats.makespan)),
        )
        results[block_size] = row

        if verbose:
            print(
                f"block={block_size} merges={row.merge_count} article_time={row.article_runtime_sec:.3f}s "
                f"graph_time={row.c_free_runtime_sec:.3f}s V={row.graph_vertices_discovered} "
                f"E={row.graph_feasible_edges}/{row.graph_edges_considered} "
                f"gain={row.gain_pct:.2f}%"
            )

    return results


def print_table(results: Dict[int, BenchmarkRow], priority_rule: PriorityRule) -> None:
    print()
    print(f"Empirical complexity benchmark: exhaustive article vs C_free ({priority_rule})")
    print()
    header = (
        f"{'Block':<8} {'Merges':>10} {'Article(s)':>12} {'C_free(s)':>12} "
        f"{'V':>8} {'E_feas':>10}"
    )
    print(header)
    print("-" * len(header))
    for block_size in sorted(results):
        row = results[block_size]
        print(
            f"{block_size:<8} {row.merge_count:>10} {row.article_runtime_sec:>12.3f} "
            f"{row.c_free_runtime_sec:>12.3f} {row.graph_vertices_discovered:>8} {row.graph_feasible_edges:>10}"
        )


def write_csv(
    results: Dict[int, BenchmarkRow],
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
            "article_best_makespan",
            "article_runtime_sec",
            "article_windows_total",
            "article_patterns_total",
            "article_cost_calls_total",
            "article_cache_misses_total",
            "c_free_makespan",
            "c_free_runtime_sec",
            "graph_vertices_discovered",
            "graph_states_expanded",
            "graph_edges_considered",
            "graph_feasible_edges",
            "graph_solution_states",
            "graph_solution_actions",
            "gain_pct",
        ])
        for block_size in sorted(results):
            row = results[block_size]
            writer.writerow([
                block_size,
                _normalize_percentage(storage_percentage),
                priority_rule,
                row.storage_count,
                row.retrieval_count,
                row.merge_count,
                f"{row.article_best_makespan:.6f}",
                f"{row.article_runtime_sec:.6f}",
                row.article_windows_total,
                row.article_patterns_total,
                row.article_cost_calls_total,
                row.article_cache_misses_total,
                f"{row.c_free_makespan:.6f}",
                f"{row.c_free_runtime_sec:.6f}",
                row.graph_vertices_discovered,
                row.graph_states_expanded,
                row.graph_edges_considered,
                row.graph_feasible_edges,
                row.graph_solution_states,
                row.graph_solution_actions,
                f"{row.gain_pct:.6f}",
            ])


def write_latex_full_table(
    results: Dict[int, BenchmarkRow],
    storage_percentage: float,
    priority_rule: PriorityRule,
    output_path: Path,
) -> None:
    row_end = chr(92) * 2
    lines: List[str] = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{rcccccccccccccccc}")
    lines.append(r"\hline")
    lines.append(
        r"Block & $s$ & $r$ & Merges & $C_{\mathrm{article}}$ & $C_{\mathrm{free}}$ & Gain (\%) & Article time (s) & $C_{\mathrm{free}}$ time (s) & Windows & Patterns & Cost calls & Cache misses & Graph vertices & Expanded states & Feasible edges & Considered edges "
        + row_end
    )
    lines.append(r"\hline")
    for block_size in sorted(results):
        row = results[block_size]
        lines.append(
            f"{block_size} & {row.storage_count} & {row.retrieval_count} & {row.merge_count} & {row.article_best_makespan:.2f} & {row.c_free_makespan:.2f} & {row.gain_pct:.2f} & {row.article_runtime_sec:.3f} & {row.c_free_runtime_sec:.3f} & {row.article_windows_total} & {row.article_patterns_total} & {row.article_cost_calls_total} & {row.article_cache_misses_total} & {row.graph_vertices_discovered} & {row.graph_states_expanded} & {row.graph_feasible_edges} & {row.graph_edges_considered} " + row_end
        )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(
        r"\caption{Full empirical comparison between the exhaustive article benchmark and the free-order graph solver (priority rule "
        + priority_rule
        + r", storage proportion "
        + f"{_normalize_percentage(storage_percentage) * 100:.0f}"
        + r"\%). The table reports solution quality, runtime, and empirical search-structure counts for both methods.}"
    )
    lines.append(r"\label{tab:article_exhaustive_vs_cfree_empirical_full}")
    lines.append(r"\end{table}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    block_sizes = [14]
    storage_percentage = 50.0
    top_floor = 20
    base_seed = 0
    priority_rule: PriorityRule = "LONGEST"
    verbose = True

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = RESULTS_DIR / "benchmark_article_exhaustive_vs_cfree_empirical.csv"
    output_tex = RESULTS_DIR / "benchmark_article_exhaustive_vs_cfree_empirical.tex"

    results = run_benchmark(
        block_sizes=block_sizes,
        storage_percentage=storage_percentage,
        top_floor=top_floor,
        base_seed=base_seed,
        priority_rule=priority_rule,
        verbose=verbose,
    )

    print_table(results, priority_rule)
    write_csv(results, storage_percentage, priority_rule, output_csv)
    write_latex_full_table(results, storage_percentage, priority_rule, output_tex)

    print()
    print(f"Wrote {output_csv.resolve()}")
    print(f"Wrote {output_tex.resolve()}")


if __name__ == "__main__":
    main()
