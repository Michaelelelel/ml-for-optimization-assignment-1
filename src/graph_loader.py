from pathlib import Path

import networkx as nx


def load_graph(path: str | Path) -> nx.Graph:
    """Load a DIMACS .col file and keep its original vertex IDs."""
    graph = nx.Graph()

    with open(path) as file:
        for line in file:
            parts = line.split()
            if not parts:
                continue

            if parts[0] == "p":
                # Include isolated vertices that never appear in an edge.
                n = int(parts[2])
                graph.add_nodes_from(range(1, n + 1))
            elif parts[0] == "e":
                graph.add_edge(int(parts[1]), int(parts[2]))

    return graph
