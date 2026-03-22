#!/usr/bin/env python3
"""
Exact local-state graph solver for a fixed merged request sequence.

This variant keeps the merged queue fixed and builds a shortest-path graph on
physical system states. Unlike the previous oracle-based implementation, it
does not call the fixed-queue conflict solver at each edge. Instead, it embeds
the lift motions, pickup/deposit service, and non-crossing constraints directly
into the graph transitions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from article_heuristic import (
    ArticleProblem,
    Request,
    format_queue,
    request_destination,
    request_origin,
)


LiftMode = Literal["idle", "pickup", "loaded_move", "deposit"]
LiftActionKind = Literal["wait", "up", "down", "service", "start_next"]


@dataclass(frozen=True)
class LiftLoadState:
    mode: LiftMode = "idle"
    request: Optional[Request] = None
    remaining: int = 0


@dataclass(frozen=True)
class FixedSequenceState:
    x1: int
    x2: int
    next_idx: int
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
class FixedSequenceGraphSolution:
    makespan: int
    merged_sequence: Tuple[Request, ...]
    queue1: Tuple[Request, ...]
    queue2: Tuple[Request, ...]
    states: Tuple[FixedSequenceState, ...]
    actions: Tuple[JointAction, ...]
    start_events: Tuple[StartEvent, ...]


def _can_assign_to_lift(problem: ArticleProblem, req: Request, lift_id: int) -> bool:
    floor = req[2]
    if lift_id == 1 and floor == problem.top_floor:
        return False
    if lift_id == 2 and floor == problem.lower_floor:
        return False
    return True


def _normalize_lift(problem: ArticleProblem, x: int, lift: LiftLoadState) -> LiftLoadState:
    cur = lift
    while True:
        if cur.mode == "pickup" and cur.remaining == 0:
            cur = LiftLoadState(mode="loaded_move", request=cur.request, remaining=0)
            continue

        if cur.mode == "loaded_move":
            req = cur.request
            if req is None:
                raise RuntimeError("Loaded move without an active request")
            if x == request_destination(req):
                cur = LiftLoadState(
                    mode="deposit",
                    request=req,
                    remaining=problem.deposit_time,
                )
                continue

        if cur.mode == "deposit" and cur.remaining == 0:
            cur = LiftLoadState()
            continue

        return cur


def normalize_state(problem: ArticleProblem, state: FixedSequenceState) -> FixedSequenceState:
    lift1 = _normalize_lift(problem, state.x1, state.lift1)
    lift2 = _normalize_lift(problem, state.x2, state.lift2)
    return FixedSequenceState(state.x1, state.x2, state.next_idx, lift1, lift2)


def is_goal(merged: Sequence[Request], state: FixedSequenceState) -> bool:
    return (
        state.next_idx >= len(merged)
        and state.lift1.mode == "idle"
        and state.lift2.mode == "idle"
    )


def _possible_actions_for_lift(
    problem: ArticleProblem,
    x: int,
    lift: LiftLoadState,
    lift_id: int,
    next_request: Optional[Request],
) -> List[LiftActionKind]:
    if lift.mode in {"pickup", "deposit"}:
        return ["service"]

    actions: List[LiftActionKind] = ["wait"]
    if x > problem.lower_floor:
        actions.append("down")
    if x < problem.top_floor:
        actions.append("up")

    if (
        lift.mode == "idle"
        and next_request is not None
        and x == request_origin(next_request)
        and _can_assign_to_lift(problem, next_request, lift_id)
    ):
        actions.append("start_next")

    return actions


def _apply_move_action(x: int, action: LiftActionKind, problem: ArticleProblem) -> Optional[int]:
    if action == "wait":
        return x
    if action == "up":
        return x + 1 if x < problem.top_floor else None
    if action == "down":
        return x - 1 if x > problem.lower_floor else None
    return None


def _start_state_for_request(problem: ArticleProblem, req: Request) -> LiftLoadState:
    return LiftLoadState(
        mode="pickup",
        request=req,
        remaining=max(problem.pickup_time - 1, 0),
    )


def _apply_action_for_lift(
    problem: ArticleProblem,
    x: int,
    lift: LiftLoadState,
    action: LiftActionKind,
    start_request: Optional[Request],
) -> Optional[Tuple[int, LiftLoadState]]:
    if lift.mode == "idle":
        if action in {"wait", "up", "down"}:
            x_next = _apply_move_action(x, action, problem)
            if x_next is None:
                return None
            return x_next, lift
        if action == "start_next":
            if start_request is None:
                return None
            return x, _start_state_for_request(problem, start_request)
        return None

    if lift.mode in {"pickup", "deposit"}:
        if action != "service" or lift.remaining <= 0:
            return None
        return x, LiftLoadState(
            mode=lift.mode,
            request=lift.request,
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
    merged: Sequence[Request],
    state: FixedSequenceState,
    action: JointAction,
) -> Optional[FixedSequenceState]:
    start1 = action.a1 == "start_next"
    start2 = action.a2 == "start_next"
    if start1 and start2:
        return None

    next_request = merged[state.next_idx] if state.next_idx < len(merged) else None
    if (start1 or start2) and next_request is None:
        return None

    out1 = _apply_action_for_lift(problem, state.x1, state.lift1, action.a1, next_request if start1 else None)
    out2 = _apply_action_for_lift(problem, state.x2, state.lift2, action.a2, next_request if start2 else None)
    if out1 is None or out2 is None:
        return None

    x1, lift1 = out1
    x2, lift2 = out2
    if not (problem.lower_floor <= x1 <= problem.top_floor and problem.lower_floor <= x2 <= problem.top_floor):
        return None
    if not x1 < x2:
        return None

    next_idx = state.next_idx + (1 if (start1 or start2) else 0)
    next_state = FixedSequenceState(x1, x2, next_idx, lift1, lift2)
    return normalize_state(problem, next_state)


def _extract_events(
    merged: Sequence[Request],
    states: Sequence[FixedSequenceState],
    actions: Sequence[JointAction],
) -> Tuple[Tuple[Request, ...], Tuple[Request, ...], Tuple[StartEvent, ...]]:
    queue1: List[Request] = []
    queue2: List[Request] = []
    events: List[StartEvent] = []

    for time, (state, action) in enumerate(zip(states, actions)):
        req = merged[state.next_idx] if state.next_idx < len(merged) else None
        if action.a1 == "start_next" and req is not None:
            queue1.append(req)
            events.append(StartEvent(time=time, lift_id=1, request=req))
        if action.a2 == "start_next" and req is not None:
            queue2.append(req)
            events.append(StartEvent(time=time, lift_id=2, request=req))

    return tuple(queue1), tuple(queue2), tuple(events)


def solve_fixed_sequence_via_graph(problem: ArticleProblem) -> FixedSequenceGraphSolution:
    merged = problem.request_queue()
    start = normalize_state(
        problem,
        FixedSequenceState(
            x1=problem.start_lift1,
            x2=problem.start_lift2,
            next_idx=0,
            lift1=LiftLoadState(),
            lift2=LiftLoadState(),
        ),
    )

    frontier = deque([start])
    visited = {start}
    parent: Dict[FixedSequenceState, Tuple[Optional[FixedSequenceState], Optional[JointAction]]] = {
        start: (None, None)
    }
    distance: Dict[FixedSequenceState, int] = {start: 0}

    while frontier:
        state = frontier.popleft()
        if is_goal(merged, state):
            states: List[FixedSequenceState] = []
            actions: List[JointAction] = []
            cur: Optional[FixedSequenceState] = state
            while cur is not None:
                prev, joint_action = parent[cur]
                states.append(cur)
                if joint_action is not None:
                    actions.append(joint_action)
                cur = prev
            states.reverse()
            actions.reverse()
            queue1, queue2, events = _extract_events(merged, states, actions)
            return FixedSequenceGraphSolution(
                makespan=distance[state],
                merged_sequence=tuple(merged),
                queue1=queue1,
                queue2=queue2,
                states=tuple(states),
                actions=tuple(actions),
                start_events=events,
            )

        next_request = merged[state.next_idx] if state.next_idx < len(merged) else None
        actions1 = _possible_actions_for_lift(problem, state.x1, state.lift1, 1, next_request)
        actions2 = _possible_actions_for_lift(problem, state.x2, state.lift2, 2, next_request)

        for a1 in actions1:
            for a2 in actions2:
                joint_action = JointAction(a1, a2)
                next_state = apply_joint_action(problem, merged, state, joint_action)
                if next_state is None or next_state in visited:
                    continue
                visited.add(next_state)
                parent[next_state] = (state, joint_action)
                distance[next_state] = distance[state] + 1
                frontier.append(next_state)

    raise RuntimeError("No feasible fixed-sequence graph solution found")


def print_solution(problem: ArticleProblem, solution: FixedSequenceGraphSolution) -> None:
    print(problem)
    print(f"Fixed merged sequence: {format_queue(solution.merged_sequence)}")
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
        merged_sequence=(("S", 0, 2), ("R", 0, 4), ("S", 1, 5), ("R", 1, 1)),
    )
    sample_solution = solve_fixed_sequence_via_graph(sample_problem)
    print_solution(sample_problem, sample_solution)
