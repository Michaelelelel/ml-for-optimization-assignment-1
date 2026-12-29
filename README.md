# Assignment 1 · Vertex coloring

Michael Hagmann and Max Fischer

Choose between SAT (MiniSat22) and Tabu Search using 28 graph features.

## Run

Run `uv sync` in the project folder. Use the project environment for both notebooks.

1. Download the [graphs](data/README.md) with `uv run python data/download_graphs.py`.
2. Run [feature extraction](data/extract_graph_features.ipynb).
3. Run `uv run python -m src.benchmark`. It skips graphs already in [benchmark.csv](results/benchmark.csv).
4. Run [algorithm selection](algorithm_selection.ipynb). Set `FINAL_ONLY=1` before starting Jupyter to reuse the [best settings](results/best_params.json) and skip the 100 trials.

The CSV files are included, so you can start at step 4. For a fresh benchmark, move the existing benchmark CSV aside first.

## Use the trained model

After downloading the graphs, run

```bash
uv run python -m src.select_algorithm data/raw/dimacs/queen5_5.col
```

## Results

The network chose the winner on 441 of 466 test graphs (94.64%). Always choosing Tabu Search got 299 right (64.16%).

[selection.csv](results/selection.csv) also includes 863 validation predictions and 50 graphs without a winner. See the notebook for the full comparison.
