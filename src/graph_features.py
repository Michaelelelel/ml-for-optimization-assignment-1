"""Adapted from Figure 1: https://www.dbai.tuwien.ac.at/staff/musliu/AlgorithmSelectionGCLION.pdf#page=4"""

from time import perf_counter

import networkx as nx
import numpy as np
from scipy.stats import entropy, variation


def graph_size_features(G: nx.Graph) -> dict:
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n == 0:
        raise ValueError("The graph must contain at least one vertex.")

    return {
        "num_vertices": n,
        "num_edges": m,
        "vertices_per_edge": n / m if m else 0,
        "edges_per_vertex": m / n,
        "density": nx.density(G),
    }


def degree_features(G: nx.Graph) -> dict:
    degrees = np.array([degree for _, degree in G.degree()])

    # Entropy measures how spread out the counts are across categories.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html
    return {
        "degree_min": degrees.min(),
        "degree_max": degrees.max(),
        "degree_mean": degrees.mean(),
        "degree_median": np.median(degrees),
        "degree_q25": np.quantile(degrees, 0.25),
        "degree_q75": np.quantile(degrees, 0.75),
        "degree_cv": variation(degrees) if degrees.any() else 0,
        "degree_entropy": entropy(nx.degree_histogram(G), base=2),
    }


def clique_features(G: nx.Graph) -> dict:
    # A clique needs a different color for each vertex, giving a lower bound.
    # https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.approximation.clique.large_clique_size.html
    return {"clique_size": nx.approximation.large_clique_size(G)}


def clustering_features(G: nx.Graph) -> dict:
    # Local clustering is the fraction of possible edges among a vertex's neighbors.
    # https://networkx.org/documentation/stable/reference/algorithms/clustering.html
    # Count triangles once via sparse adjacency matrix multiplication
    adj = nx.to_scipy_sparse_array(G, dtype=np.float64, weight=None, format="csr")
    adj.setdiag(0)
    adj.eliminate_zeros()
    degrees = np.asarray(adj.sum(axis=1)).ravel()
    twice_triangles = np.asarray(((adj @ adj).multiply(adj)).sum(axis=1)).ravel()
    possible = degrees * (degrees - 1)
    clustering = np.divide(twice_triangles, possible, out=np.zeros_like(degrees), where=possible > 0)
    total_possible = float(possible.sum())
    transitivity = float(twice_triangles.sum() / total_possible) if total_possible > 0 else 0.0

    # Use 10 equal-width bins for clustering values from 0 to 1.
    clustering_counts, _ = np.histogram(clustering, bins=10, range=(0, 1))

    return {
        # Clustering mean weights vertices equally. Transitivity weights by possible neighbor pairs.
        "transitivity": transitivity,
        "clustering_min": clustering.min(),
        "clustering_max": clustering.max(),
        "clustering_mean": clustering.mean(),
        "clustering_median": np.median(clustering),
        "clustering_q25": np.quantile(clustering, 0.25),
        "clustering_q75": np.quantile(clustering, 0.75),
        "clustering_cv": variation(clustering) if clustering.any() else 0,
        "clustering_entropy": entropy(clustering_counts, base=2),
    }


# https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.coloring.greedy_color.html
def dsatur_features(G: nx.Graph) -> dict:
    # Prioritize vertices with the most distinct neighbor colors.
    coloring = nx.greedy_color(G, strategy="DSATUR")
    return {"greedy_dsatur": len(set(coloring.values()))}


def largest_first_features(G: nx.Graph) -> dict:
    # Color the highest-degree vertices first.
    coloring = nx.greedy_color(G, strategy="largest_first")
    return {"greedy_largest_first": len(set(coloring.values()))}


def extract_features(G: nx.Graph) -> tuple[dict, dict]:
    """Return 28 graph features and separate extraction times in seconds."""
    total_start = perf_counter()
    features = {}
    timings = {}

    groups = (
        graph_size_features,
        degree_features,
        clique_features,
        clustering_features,
        dsatur_features,
        largest_first_features,
    )

    for group in groups:
        start = perf_counter()
        values = group(G)
        timings[group.__name__] = perf_counter() - start
        features.update(values)

    # Derived features
    k_dsatur = features["greedy_dsatur"]
    k_largest = features["greedy_largest_first"]
    upper = min(k_dsatur, k_largest)
    lower = features["clique_size"]

    features["greedy_ratio"] = k_dsatur / k_largest
    features["best_greedy"] = upper
    features["relative_gap"] = (upper - lower) / upper

    timings["total"] = perf_counter() - total_start
    return features, timings
