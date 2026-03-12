#!/usr/bin/env python3
"""
Two-elevator non-crossing shortest path (deterministic, discrete time).
- Floors: [-n, n]
- State: (x1, d1, x2, d2, R) where x1 < x2
- d1/d2: destination floor if loaded, or None if empty
- R: multiset (tuple) of non-started requests
- Edge weight: |R| at source state (cost convention)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple, Any
import networkx as nx


Request = Tuple[str, int]  # ("IN", i!=0) or ("OUT", j!=0)
Dest = Optional[int]       # None means "*"


def canonical_R(R: Iterable[Request]) -> Tuple[Request, ...]:
    return tuple(sorted(R))


@dataclass(frozen=True)
class State:
    x1: int
    d1: Dest
    x2: int
    d2: Dest
    R: Tuple[Request, ...]

    def __post_init__(self):
        if not (self.x1 < self.x2):
            raise ValueError("Invalid state: x1 must be < x2")


@dataclass(frozen=True)
class Action:
    kind: str
    param: Optional[Any]

    def __str__(self):
        if self.kind == "MOVE":
            return f"MOVE({self.param:+d})"
        if self.kind == "LOAD":
            return f"LOAD(R[{self.param}])"
        return "UNLOAD"


def load_is_compatible(req: Request, floor: int) -> bool:
    typ, v = req
    if typ == "IN":
        return floor == v and floor != 0
    if typ == "OUT":
        return floor == 0 and v != 0
    return False


def destination(req: Request) -> int:
    typ, v = req
    return 0 if typ == "IN" else v


def possible_actions(x: int, d: Dest, R: Tuple[Request, ...], n: int):
    actions = []

    # MOVE
    for eps in (-1, 0, 1):
        if -n <= x + eps <= n:
            actions.append(Action("MOVE", eps))

    # UNLOAD
    if d is not None and x == d:
        actions.append(Action("UNLOAD", None))

    # LOAD
    if d is None:
        for i, r in enumerate(R):
            if load_is_compatible(r, x):
                actions.append(Action("LOAD", i))

    return actions


def apply_step(state: State, a1: Action, a2: Action, n: int) -> Optional[State]:

    R0 = state.R

    # --- Elevator 1 ---
    if a1.kind == "MOVE":
        x1 = state.x1 + a1.param
        d1 = state.d1
    elif a1.kind == "UNLOAD":
        if state.d1 is None or state.x1 != state.d1:
            return None
        x1 = state.x1
        d1 = None
    elif a1.kind == "LOAD":
        if state.d1 is not None:
            return None
        idx1 = a1.param
        if not load_is_compatible(R0[idx1], state.x1):
            return None
        x1 = state.x1
        d1 = destination(R0[idx1])
    else:
        return None

    # --- Elevator 2 ---
    if a2.kind == "MOVE":
        x2 = state.x2 + a2.param
        d2 = state.d2
    elif a2.kind == "UNLOAD":
        if state.d2 is None or state.x2 != state.d2:
            return None
        x2 = state.x2
        d2 = None
    elif a2.kind == "LOAD":
        if state.d2 is not None:
            return None
        idx2 = a2.param
        if not load_is_compatible(R0[idx2], state.x2):
            return None
        x2 = state.x2
        d2 = destination(R0[idx2])
    else:
        return None

    # bounds
    if not (-n <= x1 <= n and -n <= x2 <= n):
        return None

    # non-crossing
    if not (x1 < x2):
        return None

    # --- Update R simultaneously ---
    if a1.kind == "LOAD" and a2.kind == "LOAD":
        if a1.param == a2.param:
            return None
        new_R = tuple(r for i, r in enumerate(R0)
                      if i not in (a1.param, a2.param))
    elif a1.kind == "LOAD":
        new_R = tuple(r for i, r in enumerate(R0)
                      if i != a1.param)
    elif a2.kind == "LOAD":
        new_R = tuple(r for i, r in enumerate(R0)
                      if i != a2.param)
    else:
        new_R = R0

    return State(x1, d1, x2, d2, canonical_R(new_R))


def is_goal(state: State) -> bool:
    return state.d1 is None and state.d2 is None and len(state.R) == 0


def shortest_path(n: int, x10: int, x20: int, R0: Iterable[Request]):

    if not x10 < x20:
        raise ValueError("Require x10 < x20")

    R0 = canonical_R(R0)
    s0 = State(x10, None, x20, None, R0)

    G = nx.DiGraph()
    G.add_node(s0)

    from collections import deque
    q = deque([s0])
    visited = {s0}
    goal_states = []

    while q:
        s = q.popleft()

        if is_goal(s):
            goal_states.append(s)

        A1 = possible_actions(s.x1, s.d1, s.R, n)
        A2 = possible_actions(s.x2, s.d2, s.R, n)

        weight = len(s.R)

        for a1 in A1:
            for a2 in A2:
                sp = apply_step(s, a1, a2, n)
                if sp is None:
                    continue

                G.add_edge(s, sp, weight=weight)

                if sp not in visited:
                    visited.add(sp)
                    q.append(sp)

    if not goal_states:
        print("No feasible solution found.")
        return

    super_goal = ("GOAL",)
    G.add_node(super_goal)

    for g in goal_states:
        G.add_edge(g, super_goal, weight=0)

    print(f"n={n}, expanded_states={len(visited)}, goal_states={len(goal_states)}")
    print(f"graph: |V|={G.number_of_nodes()}, |E|={G.number_of_edges()}")
    path = nx.shortest_path(G, s0, super_goal, weight="weight")
    cost = nx.shortest_path_length(G, s0, super_goal, weight="weight")

    print(f"\nShortest path cost = {cost}")
    print("States:")

    for node in path:
        if node == super_goal:
            continue
        print(node)

    print(f"\nNumber of steps = {len(path)-2}")

if __name__ == "__main__":
    n = 3
    x10 = -1
    x20 = 1
    R0 = [("IN", -2), ("IN", 2), ("OUT", 3), ("OUT", -3)]
    shortest_path(n, x10, x20, R0)