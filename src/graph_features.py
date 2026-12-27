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
    clustering = np.array(list(nx.clustering(G).values()))

    # Use 10 equal-width bins for clustering values from 0 to 1.
    clustering_counts, _ = np.histogram(clustering, bins=10, range=(0, 1))

    return {
        # Clustering mean weights vertices equally. Transitivity weights by possible neighbor pairs.
        "transitivity": nx.transitivity(G),
        "clustering_min": clustering.min(),
        "clustering_max": clustering.max(),
        "clustering_mean": clustering.mean(),
        "clustering_median": np.median(clustering),
        "clustering_q25": np.quantile(clustering, 0.25),
        "clustering_q75": np.quantile(clustering, 0.75),
        "clustering_cv": variation(clustering) if clustering.any() else 0,
        "clustering_entropy": entropy(clustering_counts, base=2),
    }


def greedy_coloring_features(G: nx.Graph) -> tuple[dict, dict]:
    # DSATUR prioritizes the most distinct neighbor colors. Largest-first uses degree.
    # https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.coloring.greedy_color.html
    start = perf_counter()
    dsatur = len(set(nx.greedy_color(G, strategy="DSATUR").values()))
    middle = perf_counter()
    largest_first = len(set(nx.greedy_color(G, strategy="largest_first").values()))
    end = perf_counter()

    features = {
        "greedy_dsatur": dsatur,
        "greedy_largest_first": largest_first,
        "greedy_ratio": dsatur / largest_first,
        "best_greedy": min(dsatur, largest_first),
    }
    timings = {"dsatur": middle - start, "largest_first": end - middle}
    return features, timings


def extract_features(G: nx.Graph) -> tuple[dict, dict]:
    """Return 28 graph features and separate extraction times in seconds."""
    total_start = perf_counter()
    features = {}
    timings = {}

    for group in (graph_size_features, degree_features, clique_features, clustering_features):
        start = perf_counter()
        features.update(group(G))
        timings[group.__name__] = perf_counter() - start

    start = perf_counter()
    greedy, greedy_times = greedy_coloring_features(G)
    timings["greedy_coloring_features"] = perf_counter() - start
    timings.update(greedy_times)
    features.update(greedy)

    upper = features["best_greedy"]
    features["relative_gap"] = (upper - features["clique_size"]) / upper
    timings["total"] = perf_counter() - total_start
    return features, timings
