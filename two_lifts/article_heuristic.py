#!/usr/bin/env python3
"""
Two-lift look-ahead heuristics from Carlo & Vis (2012).

This module reproduces the article's deterministic block setting and keeps the
search structure of the paper:
- internal order is fixed within the storage and retrieval subsequences
- each generated block comes with one fixed merged request queue
- 2C2 or 3C2 evaluates only a small number of request-to-lift assignments
  while sliding along that fixed queue

The candidate-solution evaluator follows the paper's Section 4.2 logic:
- lift positions are represented through piece-wise linear segments
- current segments are compared pairwise
- if segments are parallel, the segment finishing first is advanced
- otherwise, the overlap interval is checked for intersections
- conflicts are resolved with the three cases described in Section 4.2
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import product
from statistics import mean
from typing import Deque, Dict, Iterator, List, Literal, Optional, Sequence, Tuple
import random


RequestKind = Literal["S", "R"]
PriorityRule = Literal["L1", "L2", "LONGEST"]
Method = Literal["2C2", "3C2"]
InstructionKind = Literal["move", "hold", "hold_until"]
Request = Tuple[RequestKind, int, int]  # (kind, index within type, floor)

ARTICLE_BLOCK_SIZES: Tuple[int, ...] = (6, 8, 10)
ARTICLE_STORAGE_PERCENTAGES: Tuple[float, ...] = (0.25, 0.5, 0.75)
ARTICLE_PRIORITY_RULES: Tuple[PriorityRule, ...] = ("L1", "L2", "LONGEST")
ARTICLE_METHODS: Tuple[Method, ...] = ("2C2", "3C2")
EPS = 1e-9


@dataclass(frozen=True)
class ArticleProblem:
    top_floor: int = 20
    pickup_time: int = 3
    deposit_time: int = 3
    storages: Tuple[int, ...] = ()
    retrievals: Tuple[int, ...] = ()
    merged_sequence: Tuple[Request, ...] = ()

    @property
    def lower_floor(self) -> int:
        return -1

    @property
    def start_lift1(self) -> int:
        return 0

    @property
    def start_lift2(self) -> int:
        return self.top_floor

    @property
    def request_count(self) -> int:
        return len(self.storages) + len(self.retrievals)

    def storage_requests(self) -> Tuple[Request, ...]:
        return tuple(("S", i, floor) for i, floor in enumerate(self.storages))

    def retrieval_requests(self) -> Tuple[Request, ...]:
        return tuple(("R", i, floor) for i, floor in enumerate(self.retrievals))

    def request_queue(self) -> Tuple[Request, ...]:
        if self.merged_sequence:
            return self.merged_sequence
        return self.storage_requests() + self.retrieval_requests()


@dataclass(frozen=True)
class HeuristicResult:
    makespan: float
    merged_sequence: Tuple[Request, ...]
    queue1: Tuple[Request, ...]
    queue2: Tuple[Request, ...]


@dataclass(frozen=True)
class MeanComparison:
    mean_2c2: float
    mean_3c2: float


@dataclass(frozen=True)
class Instruction:
    kind: InstructionKind
    target: Optional[int] = None
    duration: float = 0.0
    until: Optional[float] = None


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    pos0: int
    pos1: int
    kind: InstructionKind

    @property
    def slope(self) -> int:
        if self.pos1 > self.pos0:
            return 1
        if self.pos1 < self.pos0:
            return -1
        return 0


@dataclass
class LiftEvalState:
    instructions: Deque[Instruction]
    time: float
    pos: int
    lift_id: int

    def copy(self) -> "LiftEvalState":
        return LiftEvalState(
            instructions=deque(self.instructions),
            time=self.time,
            pos=self.pos,
            lift_id=self.lift_id,
        )


def request_origin(req: Request) -> int:
    kind, _, floor = req
    return 0 if kind == "S" else floor


def request_destination(req: Request) -> int:
    kind, _, floor = req
    return floor if kind == "S" else 0


def request_floor(req: Request) -> int:
    return req[2]


def format_request(req: Request) -> str:
    kind, idx, floor = req
    return f"{kind}{idx}({floor:+d})"


def format_queue(queue: Sequence[Request]) -> str:
    return "[" + ", ".join(format_request(req) for req in queue) + "]"


def describe_problem(problem: ArticleProblem) -> str:
    storages = ", ".join(f"{floor:+d}" for floor in problem.storages) or "-"
    retrievals = ", ".join(f"{floor:+d}" for floor in problem.retrievals) or "-"
    return (
        f"Storages: [{storages}]\n"
        f"Retrievals: [{retrievals}]\n"
        f"Floors: {problem.lower_floor}..{problem.top_floor}, pickup={problem.pickup_time}, deposit={problem.deposit_time}"
    )


def generate_random_problem(
    block_size: int,
    storage_probability: float,
    seed: Optional[int] = None,
    top_floor: int = 20,
    pickup_time: int = 3,
    deposit_time: int = 3,
) -> ArticleProblem:
    rng = random.Random(seed)
    non_io_floors = [-1] + list(range(1, top_floor + 1))
    storage_count = max(0, min(block_size, int(block_size * storage_probability)))
    storage_positions = set(rng.sample(range(block_size), storage_count))
    storages: List[int] = []
    retrievals: List[int] = []
    merged_sequence: List[Request] = []

    for pos in range(block_size):
        floor = rng.choice(non_io_floors)
        if pos in storage_positions:
            idx = len(storages)
            storages.append(floor)
            merged_sequence.append(("S", idx, floor))
        else:
            idx = len(retrievals)
            retrievals.append(floor)
            merged_sequence.append(("R", idx, floor))

    return ArticleProblem(
        top_floor=top_floor,
        pickup_time=pickup_time,
        deposit_time=deposit_time,
        storages=tuple(storages),
        retrievals=tuple(retrievals),
        merged_sequence=tuple(merged_sequence),
    )


def _can_assign_to_lift(problem: ArticleProblem, req: Request, lift_id: int) -> bool:
    floor = request_floor(req)
    if lift_id == 1 and floor == problem.top_floor:
        return False
    if lift_id == 2 and floor == problem.lower_floor:
        return False
    return True


def _build_instructions(problem: ArticleProblem, queue: Sequence[Request]) -> Deque[Instruction]:
    instructions: Deque[Instruction] = deque()
    for req in queue:
        instructions.append(Instruction("move", target=request_origin(req)))
        instructions.append(Instruction("hold", duration=problem.pickup_time))
        instructions.append(Instruction("move", target=request_destination(req)))
        instructions.append(Instruction("hold", duration=problem.deposit_time))
    return instructions


def _current_segment(state: LiftEvalState) -> Optional[Segment]:
    while state.instructions:
        instr = state.instructions[0]
        if instr.kind == "move":
            target = instr.target
            if target is None:
                raise RuntimeError("Move instruction without a target")
            if target == state.pos:
                state.instructions.popleft()
                continue
            return Segment(
                start=state.time,
                end=state.time + abs(target - state.pos),
                pos0=state.pos,
                pos1=target,
                kind="move",
            )

        if instr.kind == "hold":
            if instr.duration <= EPS:
                state.instructions.popleft()
                continue
            return Segment(
                start=state.time,
                end=state.time + instr.duration,
                pos0=state.pos,
                pos1=state.pos,
                kind="hold",
            )

        if instr.kind == "hold_until":
            until = instr.until if instr.until is not None else state.time
            if until <= state.time + EPS:
                state.instructions.popleft()
                continue
            return Segment(
                start=state.time,
                end=until,
                pos0=state.pos,
                pos1=state.pos,
                kind="hold_until",
            )

        raise RuntimeError(f"Unsupported instruction kind: {instr.kind}")

    return None


def _complete_segment(state: LiftEvalState, segment: Segment) -> None:
    if not state.instructions:
        raise RuntimeError("Tried to complete a segment but there is no pending instruction")
    state.time = segment.end
    state.pos = segment.pos1
    state.instructions.popleft()


def _replace_current_instruction(state: LiftEvalState, replacement: Sequence[Instruction]) -> None:
    if not state.instructions:
        raise RuntimeError("No current instruction to replace")
    state.instructions.popleft()
    for instr in reversed(replacement):
        state.instructions.appendleft(instr)


def _position_at(segment: Segment, t: float) -> float:
    if t <= segment.start:
        return float(segment.pos0)
    if t >= segment.end:
        return float(segment.pos1)
    if abs(segment.end - segment.start) <= EPS:
        return float(segment.pos1)
    return segment.pos0 + segment.slope * (t - segment.start)


def _advance_parallel_case(state1: LiftEvalState, seg1: Segment, state2: LiftEvalState, seg2: Segment) -> None:
    if seg1.end > seg2.end + EPS:
        _complete_segment(state2, seg2)
        return
    if seg2.end > seg1.end + EPS:
        _complete_segment(state1, seg1)
        return
    _complete_segment(state1, seg1)
    _complete_segment(state2, seg2)


def _segments_intersect(seg1: Segment, seg2: Segment) -> bool:
    overlap_start = max(seg1.start, seg2.start)
    overlap_end = min(seg1.end, seg2.end)
    if overlap_start > overlap_end + EPS:
        return False

    diff_start = _position_at(seg1, overlap_start) - _position_at(seg2, overlap_start)
    diff_end = _position_at(seg1, overlap_end) - _position_at(seg2, overlap_end)
    if abs(diff_start) <= EPS or abs(diff_end) <= EPS:
        return True
    return diff_start * diff_end < 0


def _split_move_with_wait(
    state: LiftEvalState,
    stop_level: int,
    resume_time: float,
    problem: ArticleProblem,
) -> None:
    current = state.instructions[0]
    if current.kind != "move" or current.target is None:
        raise RuntimeError("Can only split a move instruction")

    stop_level = max(problem.lower_floor, min(problem.top_floor, stop_level))
    replacement: List[Instruction] = [Instruction("move", target=stop_level)]
    replacement.append(Instruction("hold_until", until=resume_time))
    replacement.append(Instruction("move", target=current.target))
    _replace_current_instruction(state, replacement)


def _remaining_workload(state: LiftEvalState) -> float:
    sim = state.copy()
    total = 0.0

    while True:
        segment = _current_segment(sim)
        if segment is None:
            break
        total += segment.end - segment.start
        _complete_segment(sim, segment)

    return total


def _choose_priority(
    rule: PriorityRule,
    lift1: LiftEvalState,
    lift2: LiftEvalState,
) -> int:
    if rule == "L1":
        return 1
    if rule == "L2":
        return 2

    workload1 = _remaining_workload(lift1)
    workload2 = _remaining_workload(lift2)
    if workload1 >= workload2:
        return 1
    return 2


def _needs_lower_idle_move(lower_pos: int, upper_segment: Segment) -> bool:
    if upper_segment.slope < 0:
        return upper_segment.pos1 <= lower_pos
    if upper_segment.slope == 0:
        return upper_segment.pos0 <= lower_pos
    return False


def _needs_upper_idle_move(upper_pos: int, lower_segment: Segment) -> bool:
    if lower_segment.slope > 0:
        return lower_segment.pos1 >= upper_pos
    if lower_segment.slope == 0:
        return lower_segment.pos0 >= upper_pos
    return False


def evaluate_assignment(
    problem: ArticleProblem,
    queue1: Sequence[Request],
    queue2: Sequence[Request],
    priority_rule: PriorityRule,
) -> float:
    lift1 = LiftEvalState(
        instructions=_build_instructions(problem, queue1),
        time=0.0,
        pos=problem.start_lift1,
        lift_id=1,
    )
    lift2 = LiftEvalState(
        instructions=_build_instructions(problem, queue2),
        time=0.0,
        pos=problem.start_lift2,
        lift_id=2,
    )
    max_iterations = 200000

    for _ in range(max_iterations):
        seg1 = _current_segment(lift1)
        seg2 = _current_segment(lift2)

        if seg1 is None and seg2 is None:
            return max(lift1.time, lift2.time)

        if seg1 is None:
            if seg2 is None:
                return max(lift1.time, lift2.time)
            if _needs_lower_idle_move(lift1.pos, seg2) and lift1.pos > problem.lower_floor:
                lift1.instructions.appendleft(Instruction("move", target=lift1.pos - 1))
                continue
            _complete_segment(lift2, seg2)
            continue

        if seg2 is None:
            if _needs_upper_idle_move(lift2.pos, seg1) and lift2.pos < problem.top_floor:
                lift2.instructions.appendleft(Instruction("move", target=lift2.pos + 1))
                continue
            _complete_segment(lift1, seg1)
            continue

        if seg1.slope == seg2.slope:
            _advance_parallel_case(lift1, seg1, lift2, seg2)
            continue

        if not _segments_intersect(seg1, seg2):
            _advance_parallel_case(lift1, seg1, lift2, seg2)
            continue

        # Section 4.2 case 2b(ii)(1): lift 1 is stationary and lift 2 must wait above it.
        if seg1.slope == 0:
            _split_move_with_wait(lift2, seg1.pos1 + 1, seg1.end, problem)
            _complete_segment(lift1, seg1)
            continue

        # Section 4.2 case 2b(ii)(2a): lift 2 is stationary and lift 1 must wait below it.
        if seg2.slope == 0:
            _split_move_with_wait(lift1, seg2.pos1 - 1, seg2.end, problem)
            _complete_segment(lift2, seg2)
            continue

        # Section 4.2 case 2b(ii)(2b): both lifts move towards each other.
        priority = _choose_priority(priority_rule, lift1.copy(), lift2.copy())
        if priority == 1:
            _split_move_with_wait(lift2, seg1.pos1 + 1, seg1.end, problem)
            _complete_segment(lift1, seg1)
        else:
            _split_move_with_wait(lift1, seg2.pos1 - 1, seg2.end, problem)
            _complete_segment(lift2, seg2)

    raise RuntimeError(
        "Segment evaluator exceeded the maximum number of iterations: "
        f"queue1={format_queue(queue1)}, queue2={format_queue(queue2)}"
    )


class AssignmentEvaluator:
    def __init__(self, problem: ArticleProblem, priority_rule: PriorityRule):
        self.problem = problem
        self.priority_rule = priority_rule
        self.cache: Dict[Tuple[Tuple[Request, ...], Tuple[Request, ...]], float] = {}

    def cost(self, queue1: Sequence[Request], queue2: Sequence[Request]) -> float:
        key = (tuple(queue1), tuple(queue2))
        if key not in self.cache:
            self.cache[key] = evaluate_assignment(self.problem, key[0], key[1], self.priority_rule)
        return self.cache[key]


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


def solve_lookahead(problem: ArticleProblem, method: Method, priority_rule: PriorityRule) -> HeuristicResult:
    evaluator = AssignmentEvaluator(problem, priority_rule)
    lookahead = 2 if method == "2C2" else 3
    merged = problem.request_queue()
    queue1: Tuple[Request, ...] = ()
    queue2: Tuple[Request, ...] = ()
    cursor = 0

    while cursor < len(merged):
        window = merged[cursor : cursor + lookahead]
        commit = min(2, len(window))
        best_pattern: Optional[Tuple[int, ...]] = None
        best_cost: Optional[float] = None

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
        makespan=final_cost,
        merged_sequence=merged,
        queue1=queue1,
        queue2=queue2,
    )


def solve_2c2(problem: ArticleProblem, priority_rule: PriorityRule) -> HeuristicResult:
    return solve_lookahead(problem, "2C2", priority_rule)


def solve_3c2(problem: ArticleProblem, priority_rule: PriorityRule) -> HeuristicResult:
    return solve_lookahead(problem, "3C2", priority_rule)


def compare_methods_mean(
    block_size: int,
    storage_percentage: float,
    priority_rule: PriorityRule,
    replications: int = 100,
    top_floor: int = 20,
    base_seed: int = 0,
) -> MeanComparison:
    costs_2c2: List[float] = []
    costs_3c2: List[float] = []

    for rep in range(replications):
        problem = generate_random_problem(
            block_size=block_size,
            storage_probability=storage_percentage,
            seed=base_seed + rep,
            top_floor=top_floor,
        )
        costs_2c2.append(solve_2c2(problem, priority_rule).makespan)
        costs_3c2.append(solve_3c2(problem, priority_rule).makespan)

    return MeanComparison(mean_2c2=mean(costs_2c2), mean_3c2=mean(costs_3c2))


def mean_makespan(
    block_size: int,
    storage_percentage: float,
    priority_rule: PriorityRule,
    method: Method,
    replications: int = 100,
    top_floor: int = 20,
    base_seed: int = 0,
) -> float:
    comparison = compare_methods_mean(
        block_size=block_size,
        storage_percentage=storage_percentage,
        priority_rule=priority_rule,
        replications=replications,
        top_floor=top_floor,
        base_seed=base_seed,
    )
    return comparison.mean_2c2 if method == "2C2" else comparison.mean_3c2


def run_article_grid(
    replications: int = 100,
    top_floor: int = 20,
    base_seed: int = 0,
) -> Dict[Tuple[PriorityRule, int, float], MeanComparison]:
    results: Dict[Tuple[PriorityRule, int, float], MeanComparison] = {}
    for priority_rule in ARTICLE_PRIORITY_RULES:
        for block_size in ARTICLE_BLOCK_SIZES:
            for storage_percentage in ARTICLE_STORAGE_PERCENTAGES:
                results[(priority_rule, block_size, storage_percentage)] = compare_methods_mean(
                    block_size=block_size,
                    storage_percentage=storage_percentage,
                    priority_rule=priority_rule,
                    replications=replications,
                    top_floor=top_floor,
                    base_seed=base_seed,
                )
    return results


if __name__ == "__main__":
    sample = generate_random_problem(block_size=6, storage_probability=0.5, seed=7)
    result_2c2 = solve_2c2(sample, "LONGEST")
    result_3c2 = solve_3c2(sample, "LONGEST")
    print(describe_problem(sample))
    print(f"2C2 makespan: {result_2c2.makespan:.2f}")
    print(f"2C2 queue1:   {format_queue(result_2c2.queue1)}")
    print(f"2C2 queue2:   {format_queue(result_2c2.queue2)}")
    print(f"3C2 makespan: {result_3c2.makespan:.2f}")
    print(f"3C2 queue1:   {format_queue(result_3c2.queue1)}")
    print(f"3C2 queue2:   {format_queue(result_3c2.queue2)}")
