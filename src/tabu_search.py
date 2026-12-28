import random
from time import perf_counter

import networkx as nx


# Search loop follows Galinier & Hao (1999), "The TS operator", p. 387.
# https://archive.alvb.in/msc/04_infoea/seminar/papers/GCGalinier_dk.pdf#page=12
def tabu_k_coloring(
    G: nx.Graph,
    k: int,
    timeout: float,
    alpha: float = 0.6,
    base_tenure: int = 9,
    seed: int = 42,
) -> bool | None:
    """Search for a coloring with at most k colors. A timeout returns None."""
    deadline = perf_counter() + timeout
    rng = random.Random(seed)

    # 1. Start with a random color for each vertex.
    colors = {u: rng.randrange(k) for u in G}
    tabu_until = {u: [0] * k for u in G}

    # 2. Count neighbors by color and count each conflicting edge once.
    neighbor_counts = {u: [0] * k for u in G}
    total_conflicts = 0

    for u, v in G.edges:
        if perf_counter() >= deadline:
            return None
        neighbor_counts[u][colors[v]] += 1
        neighbor_counts[v][colors[u]] += 1

        if colors[u] == colors[v]:
            total_conflicts += 1

    if k <= 1 and total_conflicts:
        return False

    best_conflicts = total_conflicts
    iteration = 0

    while total_conflicts > 0:
        if perf_counter() >= deadline:
            return None
        iteration += 1

        # 3. Find the best allowed moves for vertices in conflict.
        conflicting_nodes = [u for u in G if neighbor_counts[u][colors[u]] > 0]
        best_moves = []
        best_delta = float("inf")

        for u in conflicting_nodes:
            old_color = colors[u]
            current_conflicts = neighbor_counts[u][old_color]

            for new_color, new_conflicts in enumerate(neighbor_counts[u]):
                if new_color == old_color:
                    continue

                # See _tabucol in https://gcol.readthedocs.io/en/stable/_modules/gcol/node_coloring.html
                delta = new_conflicts - current_conflicts
                is_tabu = tabu_until[u][new_color] > iteration
                beats_best = total_conflicts + delta < best_conflicts
                if is_tabu and not beats_best:
                    continue

                if delta < best_delta:
                    best_delta = delta
                    best_moves = [(u, new_color)]
                elif delta == best_delta:
                    best_moves.append((u, new_color))

        if not best_moves:
            continue  # Let a tabu restriction expire.

        # 4. Choose among tied moves and temporarily forbid the reverse move.
        u, new_color = rng.choice(best_moves)
        old_color = colors[u]
        # Galinier & Hao, https://leria-info.univ-angers.fr/~jinkao.hao/papers/JMMA.pdf#page=12
        tenure = rng.randint(0, base_tenure) + int(alpha * len(conflicting_nodes))
        tabu_until[u][old_color] = iteration + tenure

        # 5. Recolor one vertex and update only its neighbors.
        colors[u] = new_color
        for v in G[u]:
            neighbor_counts[v][old_color] -= 1
            neighbor_counts[v][new_color] += 1

        total_conflicts += best_delta
        best_conflicts = min(best_conflicts, total_conflicts)

    return True
