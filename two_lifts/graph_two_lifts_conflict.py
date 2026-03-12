#!/usr/bin/env python3
"""
Exact graph solver for the two-lift conflict subproblem.

This file does only one thing: given a fixed queue for lift 1 and a fixed queue
for lift 2, it computes the optimal makespan under the non-crossing constraint
by exploring the joint state graph.

It does not search over merged S/R sequences and it does not run 2C2 or 3C2.
The queues are assumed fixed; the graph resolves only the timing/conflict part.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from article_heuristic import ArticleProblem, Request, format_queue, request_destination, request_origin


InstructionKind = Literal["move", "hold"]
ActionKind = Literal["wait", "up", "down", "service"]


@dataclass(frozen=True)
class BaseInstruction:
    kind: InstructionKind
    value: int


@dataclass(frozen=True)
class GraphState:
    x1: int
    i1: int
    h1: int
    x2: int
    i2: int
    h2: int

    def __post_init__(self) -> None:
        if not self.x1 < self.x2:
            raise ValueError("Invalid graph state: x1 must be < x2")


@dataclass(frozen=True)
class JointAction:
    a1: ActionKind
    a2: ActionKind

    def __str__(self) -> str:
        return f"({self.a1}, {self.a2})"


@dataclass(frozen=True)
class GraphSolution:
    makespan: int
    states: Tuple[GraphState, ...]
    actions: Tuple[JointAction, ...]


def build_base_instructions(problem: ArticleProblem, queue: Sequence[Request]) -> Tuple[BaseInstruction, ...]:
    instructions: List[BaseInstruction] = []
    for req in queue:
        instructions.append(BaseInstruction("move", request_origin(req)))
        instructions.append(BaseInstruction("hold", problem.pickup_time))
        instructions.append(BaseInstruction("move", request_destination(req)))
        instructions.append(BaseInstruction("hold", problem.deposit_time))
    return tuple(instructions)


def _normalize_component(
    x: int,
    i: int,
    h: int,
    instructions: Sequence[BaseInstruction],
) -> Tuple[int, int, int]:
    while i < len(instructions):
        instr = instructions[i]
        if instr.kind == "move":
            if x == instr.value:
                i += 1
                continue
            return x, i, 0

        if h == 0:
            h = instr.value
        return x, i, h

    return x, i, 0


def normalize_state(
    state: GraphState,
    instrs1: Sequence[BaseInstruction],
    instrs2: Sequence[BaseInstruction],
) -> GraphState:
    x1, i1, h1 = _normalize_component(state.x1, state.i1, state.h1, instrs1)
    x2, i2, h2 = _normalize_component(state.x2, state.i2, state.h2, instrs2)
    return GraphState(x1, i1, h1, x2, i2, h2)


def is_goal(state: GraphState, instrs1: Sequence[BaseInstruction], instrs2: Sequence[BaseInstruction]) -> bool:
    return state.i1 >= len(instrs1) and state.i2 >= len(instrs2)


def possible_actions_for_lift(
    x: int,
    i: int,
    h: int,
    instructions: Sequence[BaseInstruction],
    problem: ArticleProblem,
) -> List[ActionKind]:
    if i >= len(instructions):
        actions: List[ActionKind] = ["wait"]
        if x > problem.lower_floor:
            actions.append("down")
        if x < problem.top_floor:
            actions.append("up")
        return actions

    instr = instructions[i]
    if instr.kind == "move":
        actions = ["wait"]
        if x > problem.lower_floor:
            actions.append("down")
        if x < problem.top_floor:
            actions.append("up")
        return actions
    return ["service"]


def apply_action_for_lift(
    x: int,
    i: int,
    h: int,
    action: ActionKind,
    instructions: Sequence[BaseInstruction],
) -> Tuple[int, int, int]:
    if i >= len(instructions):
        if action == "wait":
            return x, i, h
        if action == "down":
            return x - 1, i, h
        if action == "up":
            return x + 1, i, h
        raise ValueError(f"Invalid idle action: {action}")

    instr = instructions[i]
    if instr.kind == "move":
        if action == "wait":
            return x, i, h
        if action == "down":
            return x - 1, i, h
        if action == "up":
            return x + 1, i, h
        raise ValueError(f"Invalid move action: {action}")

    if action != "service":
        raise ValueError(f"Invalid hold action: {action}")
    if h <= 0:
        raise ValueError("Cannot service with zero remaining hold time")
    h -= 1
    if h == 0:
        i += 1
    return x, i, h


def apply_joint_action(
    state: GraphState,
    action: JointAction,
    instrs1: Sequence[BaseInstruction],
    instrs2: Sequence[BaseInstruction],
    problem: ArticleProblem,
) -> Optional[GraphState]:
    x1, i1, h1 = apply_action_for_lift(state.x1, state.i1, state.h1, action.a1, instrs1)
    x2, i2, h2 = apply_action_for_lift(state.x2, state.i2, state.h2, action.a2, instrs2)

    if not (problem.lower_floor <= x1 <= problem.top_floor and problem.lower_floor <= x2 <= problem.top_floor):
        return None
    if not x1 < x2:
        return None

    next_state = GraphState(x1, i1, h1, x2, i2, h2)
    return normalize_state(next_state, instrs1, instrs2)


def solve_fixed_queues_via_graph(
    problem: ArticleProblem,
    queue1: Sequence[Request],
    queue2: Sequence[Request],
) -> GraphSolution:
    instrs1 = build_base_instructions(problem, queue1)
    instrs2 = build_base_instructions(problem, queue2)
    start = normalize_state(
        GraphState(problem.start_lift1, 0, 0, problem.start_lift2, 0, 0),
        instrs1,
        instrs2,
    )

    frontier = deque([start])
    visited = {start}
    parent: Dict[GraphState, Tuple[Optional[GraphState], Optional[JointAction]]] = {start: (None, None)}
    distance: Dict[GraphState, int] = {start: 0}

    while frontier:
        state = frontier.popleft()
        if is_goal(state, instrs1, instrs2):
            states: List[GraphState] = []
            actions: List[JointAction] = []
            cur: Optional[GraphState] = state
            while cur is not None:
                prev, action = parent[cur]
                states.append(cur)
                if action is not None:
                    actions.append(action)
                cur = prev
            states.reverse()
            actions.reverse()
            return GraphSolution(distance[state], tuple(states), tuple(actions))

        actions1 = possible_actions_for_lift(state.x1, state.i1, state.h1, instrs1, problem)
        actions2 = possible_actions_for_lift(state.x2, state.i2, state.h2, instrs2, problem)
        for a1 in actions1:
            for a2 in actions2:
                joint = JointAction(a1, a2)
                next_state = apply_joint_action(state, joint, instrs1, instrs2, problem)
                if next_state is None or next_state in visited:
                    continue
                visited.add(next_state)
                parent[next_state] = (state, joint)
                distance[next_state] = distance[state] + 1
                frontier.append(next_state)

    raise RuntimeError("No feasible graph solution found for the fixed queues")


def print_solution(solution: GraphSolution) -> None:
    print(f"Optimal makespan: {solution.makespan}")
    for step, state in enumerate(solution.states):
        print(f"state[{step}] = {state}")
        if step < len(solution.actions):
            print(f"  action[{step}] = {solution.actions[step]}")


if __name__ == "__main__":
    problem = ArticleProblem(top_floor=20, pickup_time=3, deposit_time=3)
    queue1: Tuple[Request, ...] = (("S", 0, 4), ("R", 0, 6))
    queue2: Tuple[Request, ...] = (("R", 1, 15), ("S", 1, 18))

    print("Queue 1:", format_queue(queue1))
    print("Queue 2:", format_queue(queue2))
    solution = solve_fixed_queues_via_graph(problem, queue1, queue2)
    print_solution(solution)
