from typing import Dict, List, Tuple, Optional
import simpy
from collections import deque

from controllers.utils import record_snapshot, active_idle_towards_center, choose_nearest_nonempty

# MDP solver
from controllers.mdp import MDPParams, howard_policy_iteration, State

IDLE = -1
_POLICY_CACHE: Dict[Tuple, Dict[State, int]] = {}


def _cfg_to_Pdest(cfg) -> Tuple[Tuple[float, ...], ...]:
    """Destination matrix. Uses cfg.uniform_dest else cfg.P (same convention as the simulator)."""
    n = cfg.n
    if getattr(cfg, "uniform_dest", False) or getattr(cfg, "P", None) is None:
        P = []
        for i in range(n):
            row = [0.0] * n
            for j in range(n):
                row[j] = 0.0 if j == i else 1.0 / (n - 1)
            P.append(tuple(row))
        return tuple(P)
    return tuple(tuple(float(x) for x in row) for row in cfg.P)


def _build_state(elev_floor: int, queues: Dict[int, deque], n: int, M: int) -> State:
    """State = (elev_floor, (Q0,...,Q_{n-1})) where Qi is tuple of first M destinations."""
    Qs = []
    for i in range(n):
        Qi = tuple(req.dest for req in list(queues[i])[:M])
        Qs.append(Qi)
    return (elev_floor, tuple(Qs))


def _get_policy(cfg) -> Dict[State, int]:
    """Compute or fetch cached Howard policy for this cfg."""
    Pdest = _cfg_to_Pdest(cfg)
    key = (
        cfg.n,
        cfg.M,
        tuple(float(x) for x in cfg.lambdas),
        Pdest,
        float(cfg.speed),
        float(cfg.door),
    )
    if key in _POLICY_CACHE:
        return _POLICY_CACHE[key]

    params = MDPParams(
        n=cfg.n,
        M=cfg.M,
        lambdas=tuple(float(x) for x in cfg.lambdas),
        P_dest=Pdest,
        speed=float(cfg.speed),
        door=float(cfg.door),
    )
    pi = howard_policy_iteration(params)  # must support IDLE=-1 for empty states
    _POLICY_CACHE[key] = pi
    return pi


def mdp_controller(env: simpy.Environment,
                   elev,
                   queues: Dict[int, deque],
                   cfg,
                   stats: Dict[str, List[float]],
                   wakeup_ref: List[simpy.events.Event],
                   trace: Dict[str, List[float]],
                   Verbose: Dict[str, List],
                   global_pending: List[int]):
    """
    Same structure as naif_controller, but target selection uses an MDP policy
    computed offline with Howard policy iteration on truncated FIFO state (M=cfg.M).
    """
    pi = _get_policy(cfg)

    carrying = None
    cum_wait, count = 0.0, 0
    while True:
        # 1) If carrying -> deliver.
        if carrying is not None:
            if elev.door > 0:
                yield env.timeout(elev.door)
            yield from elev.travel_to(carrying.dest)
            if elev.door > 0:
                yield env.timeout(elev.door)
            carrying.t_drop = env.now
            record_snapshot(env, elev, queues, Verbose)

            if carrying.t_create >= cfg.warmup:
                w = carrying.t_pick - carrying.t_create
                s = carrying.t_drop - carrying.t_create
                stats["completed"] += 1
                stats["wait_times"].append(w)
                stats["system_times"].append(s)
                cum_wait += w
                count += 1
                trace["t"].append(env.now)
                trace["avgW"].append(cum_wait / count)

            carrying = None
            continue

        # 2) Cabin empty: try local pickup at current floor.
        q_here = queues[elev.floor]
        if q_here:
            carrying = q_here.popleft()
            global_pending[0] = max(global_pending[0] - 1, 0)
            if elev.door > 0:
                yield env.timeout(elev.door)
            carrying.t_pick = env.now
            record_snapshot(env, elev, queues, Verbose)
            continue

        # 3) Otherwise choose target (MDP if pending, else passive/active idle).
        target: Optional[int] = None

        if global_pending[0] > 0:
            # Build truncated FIFO state and query policy
            s = _build_state(elev.floor, queues, cfg.n, cfg.M)
            a = pi.get(s, None)

            if a is None:
                # fallback: behave like naive (nearest non-empty)
                target = choose_nearest_nonempty(elev.floor, queues)
            elif a == IDLE:
                # If policy says idle but there are pending boxes, that's inconsistent.
                # Fallback to nearest non-empty.
                target = choose_nearest_nonempty(elev.floor, queues)
            else:
                target = a
        else:
            if cfg.policy == "passive":
                yield wakeup_ref[0]
                wakeup_ref[0] = simpy.Event(env)
                continue
            elif cfg.policy == "active":
                yield from active_idle_towards_center(env, elev, queues, cfg, wakeup_ref, Verbose, global_pending)
                continue

        # 5) Move to target and pickup if non-empty.
        if target is None:
            # Defensive: should not happen, but avoid crashing.
            yield wakeup_ref[0]
            wakeup_ref[0] = simpy.Event(env)
            continue

        if target != elev.floor:
            yield from elev.travel_to(target)
            record_snapshot(env, elev, queues, Verbose)

        if queues[target]:
            carrying = queues[target].popleft()
            global_pending[0] = max(global_pending[0] - 1, 0)
            if elev.door > 0:
                yield env.timeout(elev.door)
            carrying.t_pick = env.now
            record_snapshot(env, elev, queues, Verbose)
