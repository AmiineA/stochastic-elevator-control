#!/usr/bin/env python3
"""
Graph-for-conflict-only heuristic.

This module keeps the article's whole-block search structure:
- internal order is fixed inside the storage subsequence
- internal order is fixed inside the retrieval subsequence
- each generated block comes with one fixed merged request queue
- the lift assignment decisions are made with the same 2C2 / 3C2 look-ahead
  logic as in the article

The only change is the evaluator:
- instead of the article's Section 4.2 segment evaluator,
- each candidate pair of lift queues is scored by the exact graph conflict
  solver for fixed queues.

This is the "graph for conflict only heuristic" that sits between the article's
3C2 method and the full optimal graph method.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from statistics import mean
from typing import Dict, Iterator, List, Literal, Optional, Sequence, Tuple

from graph_two_lifts_conflict import solve_fixed_queues_via_graph
from article_heuristic import (
    ARTICLE_BLOCK_SIZES,
    ARTICLE_STORAGE_PERCENTAGES,
    ArticleProblem,
    HeuristicResult,
    Method,
    Request,
    describe_problem,
    format_queue,
    generate_random_problem,
)


@dataclass(frozen=True)
class GraphConflictMeans:
    mean_2c2_graph: float
    mean_3c2_graph: float


class GraphAssignmentEvaluator:
    def __init__(self, problem: ArticleProblem):
        self.problem = problem
        self.cache: Dict[Tuple[Tuple[Request, ...], Tuple[Request, ...]], int] = {}

    def cost(self, queue1: Sequence[Request], queue2: Sequence[Request]) -> int:
        key = (tuple(queue1), tuple(queue2))
        if key not in self.cache:
            self.cache[key] = solve_fixed_queues_via_graph(self.problem, key[0], key[1]).makespan
        return self.cache[key]


def _can_assign_to_lift(problem: ArticleProblem, req: Request, lift_id: int) -> bool:
    floor = req[2]
    if lift_id == 1 and floor == problem.top_floor:
        return False
    if lift_id == 2 and floor == problem.lower_floor:
        return False
    return True


def _append_assignments(
    queue1: Tuple[Request, ...],
    queue2: Tuple[Request, ...],
    requests: Sequence[Request],
    pattern: Sequence[int],
) -> Tuple[Tuple[Request, ...], Tuple[Request, ...]]:
    add1 = tuple(req for req, assigned in zip(requests, pattern) if assigned == 1)
    add2 = tuple(req for req, assigned in zip(requests, pattern) if assigned == 2)
    return queue1 + add1, queue2 + add2


def _window_patterns(problem: ArticleProblem, requests: Sequence[Request]) -> Iterator[Tuple[int, ...]]:
    for pattern in product((1, 2), repeat=len(requests)):
        feasible = True
        for req, assigned in zip(requests, pattern):
            if not _can_assign_to_lift(problem, req, assigned):
                feasible = False
                break
        if feasible:
            yield pattern


def solve_lookahead_with_graph_conflict(problem: ArticleProblem, method: Method) -> HeuristicResult:
    evaluator = GraphAssignmentEvaluator(problem)
    lookahead = 2 if method == "2C2" else 3
    merged = problem.request_queue()
    queue1: Tuple[Request, ...] = ()
    queue2: Tuple[Request, ...] = ()
    cursor = 0

    while cursor < len(merged):
        window = merged[cursor : cursor + lookahead]
        commit = min(2, len(window))
        best_pattern: Optional[Tuple[int, ...]] = None
        best_cost: Optional[int] = None

        for pattern in _window_patterns(problem, window):
            cand_q1, cand_q2 = _append_assignments(queue1, queue2, window, pattern)
            cost = evaluator.cost(cand_q1, cand_q2)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_pattern = pattern

        if best_pattern is None:
            raise RuntimeError(f"No feasible {method} assignment found for current window")

        queue1, queue2 = _append_assignments(queue1, queue2, window[:commit], best_pattern[:commit])
        cursor += commit

    final_cost = evaluator.cost(queue1, queue2)
    return HeuristicResult(
        makespan=float(final_cost),
        merged_sequence=merged,
        queue1=queue1,
        queue2=queue2,
    )


def solve_2c2_with_graph_conflict(problem: ArticleProblem) -> HeuristicResult:
    return solve_lookahead_with_graph_conflict(problem, "2C2")


def solve_3c2_with_graph_conflict(problem: ArticleProblem) -> HeuristicResult:
    return solve_lookahead_with_graph_conflict(problem, "3C2")


def mean_graph_conflict_only(
    block_size: int,
    storage_percentage: float,
    method: Method = "3C2",
    replications: int = 100,
    top_floor: int = 20,
    base_seed: int = 0,
) -> float:
    values: List[float] = []
    for rep in range(replications):
        problem = generate_random_problem(
            block_size=block_size,
            storage_probability=storage_percentage,
            seed=base_seed + rep,
            top_floor=top_floor,
        )
        result = solve_lookahead_with_graph_conflict(problem, method)
        values.append(result.makespan)
    return mean(values)


def compare_graph_conflict_only_mean(
    block_size: int,
    storage_percentage: float,
    replications: int = 100,
    top_floor: int = 20,
    base_seed: int = 0,
) -> GraphConflictMeans:
    values_2c2: List[float] = []
    values_3c2: List[float] = []
    for rep in range(replications):
        problem = generate_random_problem(
            block_size=block_size,
            storage_probability=storage_percentage,
            seed=base_seed + rep,
            top_floor=top_floor,
        )
        values_2c2.append(solve_2c2_with_graph_conflict(problem).makespan)
        values_3c2.append(solve_3c2_with_graph_conflict(problem).makespan)
    return GraphConflictMeans(mean_2c2_graph=mean(values_2c2), mean_3c2_graph=mean(values_3c2))


def run_graph_conflict_grid(
    replications: int = 100,
    top_floor: int = 20,
    base_seed: int = 0,
) -> Dict[Tuple[int, float], GraphConflictMeans]:
    results: Dict[Tuple[int, float], GraphConflictMeans] = {}
    for block_size in ARTICLE_BLOCK_SIZES:
        for storage_percentage in ARTICLE_STORAGE_PERCENTAGES:
            results[(block_size, storage_percentage)] = compare_graph_conflict_only_mean(
                block_size=block_size,
                storage_percentage=storage_percentage,
                replications=replications,
                top_floor=top_floor,
                base_seed=base_seed,
            )
    return results


def main() -> None:
    block_size = 6
    storage_percentage = 0.5
    top_floor = 20
    seed = 7

    sample = generate_random_problem(
        block_size=block_size,
        storage_probability=storage_percentage,
        seed=seed,
        top_floor=top_floor,
    )
    result = solve_3c2_with_graph_conflict(sample)
    print(describe_problem(sample))
    print(f"Graph-conflict-only 3C2 makespan: {result.makespan:.2f}")
    print(f"Queue 1: {format_queue(result.queue1)}")
    print(f"Queue 2: {format_queue(result.queue2)}")


if __name__ == "__main__":
    main()
