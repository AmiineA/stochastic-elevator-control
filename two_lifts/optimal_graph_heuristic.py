#!/usr/bin/env python3
"""
Shortest-path graph solver for the whole two-lift block.

This file builds a genuine state graph for the whole deterministic block:
- the internal order of storages is enforced by a single counter next_s
- the internal order of retrievals is enforced by a single counter next_r
- the graph chooses whether the next started request is the next storage or the
  next retrieval
- the graph also chooses which lift starts that request, as well as the motion,
  waiting, and yielding decisions needed to respect x1 < x2 at all times

Unlike the previous brute-force version, this solver does not enumerate all
merged S/R sequences or all lift assignments outside the graph. The interleaving
choices are encoded directly as transitions of the shortest-path search.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from article_heuristic import ArticleProblem, Request, format_queue


LiftMode = Literal["idle", "pickup", "loaded_move", "deposit"]
LiftActionKind = Literal["wait", "up", "down", "service", "start_S", "start_R"]
RequestKind = Literal["S", "R"]


@dataclass(frozen=True)
class LiftLoadState:
    mode: LiftMode = "idle"
    kind: Optional[RequestKind] = None
    floor: int = 0
    remaining: int = 0


@dataclass(frozen=True)
class WholeBlockState:
    x1: int
    x2: int
    next_s: int
    next_r: int
    lift1: LiftLoadState
    lift2: LiftLoadState

    def __post_init__(self) -> None:
        if not self.x1 < self.x2:
            raise ValueError("Invalid graph state: x1 must be < x2")


@dataclass(frozen=True)
class JointAction:
    a1: LiftActionKind
    a2: LiftActionKind

    def __str__(self) -> str:
        return f"({self.a1}, {self.a2})"


@dataclass(frozen=True)
class StartEvent:
    time: int
    lift_id: int
    request: Request


@dataclass(frozen=True)
class WholeBlockSolution:
    makespan: int
    states: Tuple[WholeBlockState, ...]
    actions: Tuple[JointAction, ...]
    queue1: Tuple[Request, ...]
    queue2: Tuple[Request, ...]
    start_events: Tuple[StartEvent, ...]


def _request_origin(kind: RequestKind, floor: int) -> int:
    return 0 if kind == "S" else floor


def _request_destination(kind: RequestKind, floor: int) -> int:
    return floor if kind == "S" else 0


def _can_assign_to_lift(problem: ArticleProblem, kind: RequestKind, floor: int, lift_id: int) -> bool:
    if lift_id == 1 and floor == problem.top_floor:
        return False
    if lift_id == 2 and floor == problem.lower_floor:
        return False
    return True


def _normalize_lift(problem: ArticleProblem, x: int, lift: LiftLoadState) -> LiftLoadState:
    cur = lift
    while True:
        if cur.mode == "pickup" and cur.remaining == 0:
            cur = LiftLoadState(mode="loaded_move", kind=cur.kind, floor=cur.floor, remaining=0)
            continue

        if cur.mode == "loaded_move":
            if cur.kind is None:
                raise RuntimeError("Loaded move without an active request")
            if x == _request_destination(cur.kind, cur.floor):
                cur = LiftLoadState(
                    mode="deposit",
                    kind=cur.kind,
                    floor=cur.floor,
                    remaining=problem.deposit_time,
                )
                continue

        if cur.mode == "deposit" and cur.remaining == 0:
            cur = LiftLoadState()
            continue

        return cur


def normalize_state(problem: ArticleProblem, state: WholeBlockState) -> WholeBlockState:
    lift1 = _normalize_lift(problem, state.x1, state.lift1)
    lift2 = _normalize_lift(problem, state.x2, state.lift2)
    return WholeBlockState(state.x1, state.x2, state.next_s, state.next_r, lift1, lift2)


def is_goal(problem: ArticleProblem, state: WholeBlockState) -> bool:
    return (
        state.next_s >= len(problem.storages)
        and state.next_r >= len(problem.retrievals)
        and state.lift1.mode == "idle"
        and state.lift2.mode == "idle"
    )


def _possible_actions_for_lift(
    problem: ArticleProblem,
    x: int,
    lift: LiftLoadState,
    lift_id: int,
    next_s: int,
    next_r: int,
) -> List[LiftActionKind]:
    if lift.mode in {"pickup", "deposit"}:
        return ["service"]

    actions: List[LiftActionKind] = ["wait"]
    if x > problem.lower_floor:
        actions.append("down")
    if x < problem.top_floor:
        actions.append("up")

    if lift.mode == "idle":
        if next_s < len(problem.storages):
            floor_s = problem.storages[next_s]
            if x == _request_origin("S", floor_s) and _can_assign_to_lift(problem, "S", floor_s, lift_id):
                actions.append("start_S")
        if next_r < len(problem.retrievals):
            floor_r = problem.retrievals[next_r]
            if x == _request_origin("R", floor_r) and _can_assign_to_lift(problem, "R", floor_r, lift_id):
                actions.append("start_R")

    return actions


def _apply_move_action(x: int, action: LiftActionKind, problem: ArticleProblem) -> Optional[int]:
    if action == "wait":
        return x
    if action == "up":
        return x + 1 if x < problem.top_floor else None
    if action == "down":
        return x - 1 if x > problem.lower_floor else None
    return None


def _start_state_for_request(problem: ArticleProblem, kind: RequestKind, floor: int) -> LiftLoadState:
    return LiftLoadState(
        mode="pickup",
        kind=kind,
        floor=floor,
        remaining=max(problem.pickup_time - 1, 0),
    )


def _apply_action_for_lift(
    problem: ArticleProblem,
    x: int,
    lift: LiftLoadState,
    action: LiftActionKind,
    kind: Optional[RequestKind],
    floor: Optional[int],
) -> Optional[Tuple[int, LiftLoadState]]:
    if lift.mode == "idle":
        if action in {"wait", "up", "down"}:
            x_next = _apply_move_action(x, action, problem)
            if x_next is None:
                return None
            return x_next, lift
        if action in {"start_S", "start_R"}:
            if kind is None or floor is None:
                return None
            return x, _start_state_for_request(problem, kind, floor)
        return None

    if lift.mode in {"pickup", "deposit"}:
        if action != "service" or lift.remaining <= 0:
            return None
        return x, LiftLoadState(
            mode=lift.mode,
            kind=lift.kind,
            floor=lift.floor,
            remaining=lift.remaining - 1,
        )

    if lift.mode == "loaded_move":
        if action not in {"wait", "up", "down"}:
            return None
        x_next = _apply_move_action(x, action, problem)
        if x_next is None:
            return None
        return x_next, lift

    raise RuntimeError(f"Unknown lift mode: {lift.mode}")


def apply_joint_action(
    problem: ArticleProblem,
    state: WholeBlockState,
    action: JointAction,
) -> Optional[WholeBlockState]:
    start_s_1 = action.a1 == "start_S"
    start_s_2 = action.a2 == "start_S"
    start_r_1 = action.a1 == "start_R"
    start_r_2 = action.a2 == "start_R"

    if start_s_1 and start_s_2:
        return None
    if start_r_1 and start_r_2:
        return None
    if (start_s_1 or start_s_2) and state.next_s >= len(problem.storages):
        return None
    if (start_r_1 or start_r_2) and state.next_r >= len(problem.retrievals):
        return None

    floor_s = problem.storages[state.next_s] if state.next_s < len(problem.storages) else None
    floor_r = problem.retrievals[state.next_r] if state.next_r < len(problem.retrievals) else None

    req1_kind: Optional[RequestKind] = None
    req1_floor: Optional[int] = None
    if action.a1 == "start_S":
        req1_kind, req1_floor = "S", floor_s
    elif action.a1 == "start_R":
        req1_kind, req1_floor = "R", floor_r

    req2_kind: Optional[RequestKind] = None
    req2_floor: Optional[int] = None
    if action.a2 == "start_S":
        req2_kind, req2_floor = "S", floor_s
    elif action.a2 == "start_R":
        req2_kind, req2_floor = "R", floor_r

    out1 = _apply_action_for_lift(problem, state.x1, state.lift1, action.a1, req1_kind, req1_floor)
    out2 = _apply_action_for_lift(problem, state.x2, state.lift2, action.a2, req2_kind, req2_floor)
    if out1 is None or out2 is None:
        return None

    x1, lift1 = out1
    x2, lift2 = out2
    if not (problem.lower_floor <= x1 <= problem.top_floor and problem.lower_floor <= x2 <= problem.top_floor):
        return None
    if not x1 < x2:
        return None

    next_s = state.next_s + (1 if (start_s_1 or start_s_2) else 0)
    next_r = state.next_r + (1 if (start_r_1 or start_r_2) else 0)
    next_state = WholeBlockState(x1, x2, next_s, next_r, lift1, lift2)
    return normalize_state(problem, next_state)


def _extract_events(
    problem: ArticleProblem,
    states: Sequence[WholeBlockState],
    actions: Sequence[JointAction],
) -> Tuple[Tuple[Request, ...], Tuple[Request, ...], Tuple[StartEvent, ...]]:
    queue1: List[Request] = []
    queue2: List[Request] = []
    events: List[StartEvent] = []

    for time, (state, action) in enumerate(zip(states, actions)):
        if action.a1 == "start_S":
            req = ("S", state.next_s, problem.storages[state.next_s])
            queue1.append(req)
            events.append(StartEvent(time=time, lift_id=1, request=req))
        elif action.a1 == "start_R":
            req = ("R", state.next_r, problem.retrievals[state.next_r])
            queue1.append(req)
            events.append(StartEvent(time=time, lift_id=1, request=req))

        if action.a2 == "start_S":
            req = ("S", state.next_s, problem.storages[state.next_s])
            queue2.append(req)
            events.append(StartEvent(time=time, lift_id=2, request=req))
        elif action.a2 == "start_R":
            req = ("R", state.next_r, problem.retrievals[state.next_r])
            queue2.append(req)
            events.append(StartEvent(time=time, lift_id=2, request=req))

    return tuple(queue1), tuple(queue2), tuple(events)


def solve_whole_block_via_graph(problem: ArticleProblem) -> WholeBlockSolution:
    start = normalize_state(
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

    frontier = deque([start])
    visited = {start}
    parent: Dict[WholeBlockState, Tuple[Optional[WholeBlockState], Optional[JointAction]]] = {
        start: (None, None)
    }
    distance: Dict[WholeBlockState, int] = {start: 0}

    while frontier:
        state = frontier.popleft()
        if is_goal(problem, state):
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
            queue1, queue2, events = _extract_events(problem, states, actions)
            return WholeBlockSolution(
                makespan=distance[state],
                states=tuple(states),
                actions=tuple(actions),
                queue1=queue1,
                queue2=queue2,
                start_events=events,
            )

        actions1 = _possible_actions_for_lift(problem, state.x1, state.lift1, 1, state.next_s, state.next_r)
        actions2 = _possible_actions_for_lift(problem, state.x2, state.lift2, 2, state.next_s, state.next_r)
        for a1 in actions1:
            for a2 in actions2:
                joint_action = JointAction(a1, a2)
                next_state = apply_joint_action(problem, state, joint_action)
                if next_state is None or next_state in visited:
                    continue
                visited.add(next_state)
                parent[next_state] = (state, joint_action)
                distance[next_state] = distance[state] + 1
                frontier.append(next_state)

    raise RuntimeError("No feasible whole-block graph solution found")


def print_solution(problem: ArticleProblem, solution: WholeBlockSolution) -> None:
    print(problem)
    print(f"Optimal graph makespan: {solution.makespan}")
    print(f"Queue 1: {format_queue(solution.queue1)}")
    print(f"Queue 2: {format_queue(solution.queue2)}")
    for event in solution.start_events:
        print(f"t={event.time:>3} lift {event.lift_id} starts {event.request}")


if __name__ == "__main__":
    sample_problem = ArticleProblem(
        top_floor=6,
        pickup_time=3,
        deposit_time=3,
        storages=(2, 5),
        retrievals=(4, 1),
    )
    sample_solution = solve_whole_block_via_graph(sample_problem)
    print_solution(sample_problem, sample_solution)
