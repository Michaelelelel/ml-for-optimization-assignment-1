import csv
import os
from math import sqrt
from pathlib import Path
from time import perf_counter

from joblib import Parallel, delayed

from .graph_loader import load_graph
from .sat_solver import solve_k_coloring
from .tabu_search import tabu_k_coloring


def paper_timeout(G, dataset):
    """Time limit in seconds for each solver at each k."""
    # Musliu & Schwengerer (2013), section 3.3
    # https://www.dbai.tuwien.ac.at/staff/musliu/AlgorithmSelectionGCLION.pdf#page=6
    factors = {"dimacs": 15, "chi500": 5, "chi1000": 3}
    timeout = sqrt(G.number_of_edges()) * factors[dataset]
    # Cap each solver at 6 minutes per k instead of the paper's 1 hour.
    return min(timeout, 360)


def benchmark_graph(G, best_greedy, clique_size, timeout):
    """Compare by fewest colors first, then by time at that k."""
    sat_best_k = None
    tabu_best_k = None
    sat_total_time = 0.0
    tabu_total_time = 0.0
    winner = "TIE"

    # Start one color below greedy, unless greedy already matches the clique size.
    k = max(best_greedy - 1, clique_size)

    while True:
        start = perf_counter()
        sat = solve_k_coloring(G, k, timeout)
        sat_time = perf_counter() - start
        sat_total_time += sat_time

        start = perf_counter()
        tabu = tabu_k_coloring(G, k, timeout)
        tabu_time = perf_counter() - start
        tabu_total_time += tabu_time

        # Only count colorings found within the time limit.
        sat_solved = sat is True and sat_time <= timeout
        tabu_solved = tabu is True and tabu_time <= timeout
        if sat_solved:
            sat_best_k = k
        if tabu_solved:
            tabu_best_k = k

        # If neither improved on greedy, try the greedy target once.
        if not sat_solved and not tabu_solved:
            if sat_best_k is None and k < best_greedy:
                k = best_greedy
                continue
            break

        if not tabu_solved:
            winner = "SAT"
            break
        if not sat_solved:
            winner = "TABU"
            break

        # Both solved this k. Remember the faster one before trying fewer colors.
        if sat_time < tabu_time:
            winner = "SAT"
        elif tabu_time < sat_time:
            winner = "TABU"
        else:
            winner = "TIE"

        if k == clique_size or k == best_greedy:
            break
        k -= 1

    return winner, sat_best_k, tabu_best_k, sat_total_time, tabu_total_time


def run_one_graph(graph):
    dataset = graph["dataset"]
    graph_id = graph["graph_id"]
    G = load_graph(Path("data/raw") / dataset / f"{graph_id}.col")
    timeout = paper_timeout(G, dataset)
    best_greedy = int(graph["best_greedy"])
    clique_size = int(graph["clique_size"])

    winner, sat_k, tabu_k, sat_time, tabu_time = benchmark_graph(
        G, best_greedy, clique_size, timeout
    )
    return dataset, graph_id, winner, sat_k, tabu_k, sat_time, tabu_time, timeout


def run():
    workers = int(os.getenv("N_JOBS", "2"))
    results = Path("results/benchmark.csv")
    results.parent.mkdir(exist_ok=True)

    # Skip graphs already saved by a previous run.
    done = set()
    if results.exists():
        with results.open() as file:
            for row in csv.DictReader(file):
                done.add((row["dataset"], row["graph_id"]))

    pending = []
    with Path("data/processed/features.csv").open() as file:
        for graph in csv.DictReader(file):
            if (graph["dataset"], graph["graph_id"]) not in done:
                pending.append(graph)

    print(f"{len(pending)} graphs remaining, {workers} workers", flush=True)

    with results.open("a", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(["dataset", "graph_id", "winner", "sat_best_k", "tabu_best_k",
                             "sat_total_time", "tabu_total_time", "timeout"])

        # Workers solve separate graphs. Only the main process writes the CSV.
        parallel = Parallel(n_jobs=workers, return_as="generator_unordered", batch_size=1)
        rows = parallel(delayed(run_one_graph)(graph) for graph in pending)
        for i, row in enumerate(rows, start=1):
            writer.writerow(row)
            file.flush()
            print(f"{i}/{len(pending)} saved", flush=True)


if __name__ == "__main__":
    run()
