from itertools import combinations
from time import perf_counter

import networkx as nx
from pysat.solvers import Solver


def solve_k_coloring(G: nx.Graph, k: int, timeout: float) -> bool | None:
    """Return True for a coloring, False for not possible and None for timeout."""
    deadline = perf_counter() + timeout
    if not G:
        return True
    if k <= 0:
        return False

    # variables[v][c] means vertex v has color c.
    variables = {}
    for i, v in enumerate(G):
        if perf_counter() >= deadline:
            return None
        start = i * k + 1
        variables[v] = list(range(start, start + k))

    with Solver(name="minisat22") as solver:
        # 1. Each vertex has at least one color.
        for v in G:
            if perf_counter() >= deadline:
                return None
            solver.add_clause(variables[v])

        # 2. Each vertex has at most one color.
        #for v in G:
        #    if perf_counter() >= deadline:
        #        return None
        #    for a, b in combinations(variables[v], 2):
        #        solver.add_clause([-a, -b])

        # 3. Adjacent vertices have different colors.
        for u, v in G.edges:
            if perf_counter() >= deadline:
                return None
            for c in range(k):
                solver.add_clause([-variables[u][c], -variables[v][c]])

        # Check the wall-clock deadline between batches of SAT conflicts.
        while perf_counter() < deadline:
            solver.conf_budget(1000)
            result = solver.solve_limited()
            if result is not None:
                return result if perf_counter() < deadline else None

    return None
