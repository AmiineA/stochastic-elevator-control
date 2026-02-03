import math
import itertools
from dataclasses import dataclass
from typing import Dict, Tuple, List, Iterable, Optional
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

State = Tuple[int, Tuple[Tuple[int, ...], ...]]  # (elevator_floor, (Queue0, Q1, ..., Q_{n-1}))
Action = int  # pickup floor index

@dataclass(frozen=True)
class MDPParams:
    n: int
    M: int
    lambdas: Tuple[float, ...]          # lambda_i per floor
    P_dest: Tuple[Tuple[float, ...], ...]  # P_dest[i][j], with P_dest[i][i]=0
    speed: float = 1.0                  # time per floor step (multiply distance)
    door: float = 0.0                   # constant per cycle

def poisson_pmf(k: int, mu: float) -> float:
    # stable enough for small mu, small k
    return math.exp(-mu) * (mu ** k) / math.factorial(k)

def poisson_tail_ge(k: int, mu: float) -> float:
    # P(N >= k) = 1 - sum_{r=0}^{k-1} pmf(r)
    s = 0.0
    for r in range(k):
        s += poisson_pmf(r, mu)
    return max(0.0, 1.0 - s)

def all_fifo_queues_for_floor(i: int, n: int, M: int) -> List[Tuple[int, ...]]:
    """All FIFO sequences of length 0..M with destinations in {0..n-1}-{i}."""
    dests = [d for d in range(n) if d != i]
    out: List[Tuple[int, ...]] = [tuple()]
    for m in range(1, M + 1):
        for seq in itertools.product(dests, repeat=m):
            out.append(tuple(seq))
    return out

def enumerate_states(n: int, M: int) -> List[State]:
    """Enumerate all states (l, Q_0..Q_{n-1}) with each Q_i length<=M."""
    per_floor = [all_fifo_queues_for_floor(i, n, M) for i in range(n)]
    states: List[State] = []
    for l in range(n):
        for queues in itertools.product(*per_floor):
            states.append((l, tuple(queues)))
    return states

def admissible_actions(state: State) -> List[Action]:
    _, queues = state
    return [i for i, Qi in enumerate(queues) if len(Qi) > 0]

def cycle_time(params: MDPParams, l: int, a: int, h: int) -> float:
    dist = abs(l - a) + abs(a - h)
    return params.speed * dist + params.door

def immediate_cost(params: MDPParams, state: State, a: int) -> float:
    """
    Queue-based one-step cost (as in the report):
      c = T * (total boxes currently waiting) + 0.5 * (sum lambdas) * T^2
    where T is deterministic given head destination.
    """
    l, queues = state
    h = queues[a][0]
    T = cycle_time(params, l, a, h)
    total_boxes = sum(len(Qi) for Qi in queues)
    lam_sum = sum(params.lambdas)
    return T * total_boxes + 0.5 * lam_sum * (T ** 2)

def per_floor_append_distribution(
    params: MDPParams,
    floor_i: int,
    base_queue: Tuple[int, ...],
    T: float
    ) -> Dict[Tuple[int, ...], float]:
    """
    Distribution over resulting queue at floor_i after Poisson arrivals during time T,
    appended FIFO, truncated at length M by dropping overflow.
    """
    M = params.M
    m0 = len(base_queue)
    cap = M - m0
    if cap <= 0:
        return {base_queue: 1.0}

    mu = params.lambdas[floor_i] * T
    P = params.P_dest[floor_i]

    # Allowed destinations (excluding self), but P may already have zero at i.
    dests = [d for d in range(params.n) if d != floor_i and P[d] > 0.0]

    out: Dict[Tuple[int, ...], float] = {}

    # k < cap : exactly k arrivals
    for k in range(cap):
        pk = poisson_pmf(k, mu)
        if pk == 0.0:
            continue
        if k == 0:
            out[base_queue] = out.get(base_queue, 0.0) + pk
        else:
            for seq in itertools.product(dests, repeat=k):
                pseq = 1.0
                for d in seq:
                    pseq *= P[d]
                q_new = base_queue + tuple(seq)
                out[q_new] = out.get(q_new, 0.0) + pk * pseq

    # k == cap : >= cap arrivals contribute (full to capacity)
    p_ge = poisson_tail_ge(cap, mu)
    if p_ge > 0.0:
        for seq in itertools.product(dests, repeat=cap):
            pseq = 1.0
            for d in seq:
                pseq *= P[d]
            q_new = base_queue + tuple(seq)
            out[q_new] = out.get(q_new, 0.0) + p_ge * pseq

    # normalize defensively
    s = sum(out.values())
    if s > 0:
        for k in list(out.keys()):
            out[k] /= s
    else:
        out = {base_queue: 1.0}
    return out

def transition_distribution(params: MDPParams, state: State, a: int) -> Dict[State, float]:
    """
    Exact truncated transition kernel for action a in state:
      - serve head of floor a => destination h (deterministic)
      - elevator ends at h
      - arrivals occur independently per floor during deterministic cycle time T
    """
    l, queues = state
    h = queues[a][0]
    T = cycle_time(params, l, a, h)

    # base queues after removing head from a
    base = list(queues)
    base[a] = tuple(base[a][1:])  # pop FIFO head

    # build independent distributions for each floor
    per_floor_dists: List[Dict[Tuple[int, ...], float]] = []
    for i in range(params.n):
        per_floor_dists.append(per_floor_append_distribution(params, i, base[i], T))

    next_dist: Dict[State, float] = {}
    # combine by cartesian product across floors
    items = [list(d.items()) for d in per_floor_dists]
    for choices in itertools.product(*items):
        prob = 1.0
        next_queues: List[Tuple[int, ...]] = []
        for (q_i, p_i) in choices:
            prob *= p_i
            next_queues.append(q_i)
        ns: State = (h, tuple(next_queues))
        next_dist[ns] = next_dist.get(ns, 0.0) + prob

    # normalize defensively
    s = sum(next_dist.values())
    if s > 0:
        for k in list(next_dist.keys()):
            next_dist[k] /= s
    return next_dist

def howard_policy_iteration(params: MDPParams, max_iter: int = 200) -> Dict[State, Action]:
    """
    Howard's policy iteration for the average-cost MDP with FIFO destinations in the state.

    State:  x = (l, (Q0, Q1, ..., Q_{n-1}))
      - l is elevator floor in {0,...,n-1}
      - Qi is a FIFO tuple of destinations, length <= M, each dest != i

    Actions:
      - if some queue nonempty: pick-up floor a in { i : len(Qi)>0 }
      - if all queues empty: IDLE action a = -1 ("stay put")
          * model: wait until the FIRST arrival occurs (race of exponentials)
          * time to first arrival ~ Exp(Lambda), Lambda = sum_i lambda_i
          * next floor i chosen with prob lambda_i / Lambda
          * destination d drawn from P_dest[i][d]
          * elevator floor stays l
          * cost for idle step = 0 (no boxes waiting while system empty; decision epoch at arrival)

    Returns:
      policy: dict mapping State -> Action (pickup floor or -1 for idle in empty states)
    """


    IDLE = -1

    # --- state space ---
    states = enumerate_states(params.n, params.M)
    idx = {s: i for i, s in enumerate(states)}
    N = len(states)

    # reference state for normalization h(x0)=0
    empty_queues = tuple(tuple() for _ in range(params.n))
    x0: State = (0, empty_queues)
    x0_idx = idx.get(x0, 0)

    def admissible_actions_with_idle(s: State) -> List[int]:
        acts = admissible_actions(s)
        return acts if acts else [IDLE]

    # --- initialize policy (nearest nonempty, else IDLE) ---
    policy = [IDLE] * N
    for i, s in enumerate(states):
        acts = admissible_actions(s)
        if not acts:
            policy[i] = IDLE
        else:
            l, _ = s
            policy[i] = min(acts, key=lambda a: abs(a - l))

    # --- caches ---
    trans_cache: Dict[Tuple[int, int], Dict[int, float]] = {}
    cost_cache: Dict[Tuple[int, int], float] = {}

    # --- IDLE transition model (first-arrival embedding) ---
    def idle_transition_distribution(state: State) -> Dict[State, float]:
        l, queues = state
        # If not empty, IDLE shouldn't be used, but define it anyway safely:
        if any(len(Qi) > 0 for Qi in queues):
            return {state: 1.0}

        Lambda = sum(params.lambdas)
        if Lambda <= 0.0:
            # No arrivals possible: absorbing empty
            return {state: 1.0}

        out: Dict[State, float] = {}
        for i_floor, lam in enumerate(params.lambdas):
            if lam <= 0.0:
                continue
            p_floor = lam / Lambda
            Prow = params.P_dest[i_floor]

            # allowed destinations: all except i_floor, with positive probability
            for d in range(params.n):
                if d == i_floor:
                    continue
                p_d = Prow[d]
                if p_d <= 0.0:
                    continue

                new_queues = list(queues)
                # append one arrival (queue currently empty everywhere)
                # if M==0, it will remain empty (M>=1 in practice).
                if params.M > 0:
                    new_queues[i_floor] = (d,)
                ns: State = (l, tuple(new_queues))
                out[ns] = out.get(ns, 0.0) + p_floor * p_d

        # normalize defensively
        sprob = sum(out.values())
        if sprob > 0:
            for k in list(out.keys()):
                out[k] /= sprob
        else:
            out = {state: 1.0}
        return out

    def get_trans(i_state: int, a: int) -> Dict[int, float]:
        key = (i_state, a)
        if key in trans_cache:
            return trans_cache[key]

        s = states[i_state]
        if a == IDLE:
            dist = idle_transition_distribution(s)
        else:
            dist = transition_distribution(params, s, a)

        dist_idx = {idx[ns]: p for ns, p in dist.items()}
        trans_cache[key] = dist_idx
        return dist_idx

    def get_cost(i_state: int, a: int) -> float:
        key = (i_state, a)
        if key in cost_cache:
            return cost_cache[key]
        if a == IDLE:
            c = 0.0
        else:
            c = immediate_cost(params, states[i_state], a)
        cost_cache[key] = c
        return c

    # --- Howard iterations ---
    for _it in range(max_iter):
        # ===== Policy evaluation: solve (N+1)x(N+1) system for h (all states) and g =====
        # Unknowns u = [h_0,...,h_{N-1}, g]
        g_col = N
        rows, cols, data = [], [], []
        b = np.zeros(N + 1, dtype=float)

        for i in range(N):
            a = policy[i]
            rows.append(i); cols.append(i); data.append(1.0)        # A[i,i] = 1
            rows.append(i); cols.append(g_col); data.append(-1.0)   # A[i,g] = -1

            pij = get_trans(i, a)
            for j, p in pij.items():
                rows.append(i); cols.append(j); data.append(-p)     # A[i,j] -= p

            b[i] = get_cost(i, a)

        # normalization row: h(x0)=0
        rows.append(N); cols.append(x0_idx); data.append(1.0)
        b[N] = 0.0

        A = sp.csr_matrix((data, (rows, cols)), shape=(N + 1, N + 1))
        A.sum_duplicates()

        u = spla.spsolve(A, b)
        h = u[:N]
        # g = u[g_col]


        # ===== Policy improvement =====
        changed = 0
        for i, s in enumerate(states):
            acts = admissible_actions_with_idle(s)
            best_a = policy[i]
            best_q = float("inf")

            for a in acts:
                q = get_cost(i, a)
                pij = get_trans(i, a)
                q += sum(p * h[j] for j, p in pij.items())
                if q < best_q - 1e-12:
                    best_q = q
                    best_a = a

            if best_a != policy[i]:
                policy[i] = best_a
                changed += 1

        if changed == 0:
            break

    return {states[i]: policy[i] for i in range(N)}
