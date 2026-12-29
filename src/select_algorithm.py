import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from .graph_features import extract_features
from .graph_loader import load_graph


def build_model(params, inputs):
    activation = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
    layers = []

    for i in range(params["layers"]):
        neurons = params[f"neurons_{i}"]
        layers.append(nn.Linear(inputs, neurons))
        layers.append(activation[params["activation"]]())
        layers.append(nn.Dropout(params["dropout"]))
        inputs = neurons

    layers.append(nn.Linear(inputs, 1))
    return nn.Sequential(*layers)


def select_algorithm(path):
    """Choose SAT or TABU for a DIMACS graph."""
    settings = json.loads(Path("results/best_params.json").read_text())
    scaler = joblib.load("results/scaler.pkl")
    model = build_model(settings["params"], len(settings["features"]))
    weights = torch.load("results/model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()

    features, _ = extract_features(load_graph(path))
    # Use the same feature order and scaling as during training.
    row = [features[name] for name in settings["features"]]
    x = scaler.transform(np.array([row], dtype=np.float32))

    with torch.no_grad():
        score = model(torch.from_numpy(x)).item()
    return "SAT" if score > 0 else "TABU"


if __name__ == "__main__":
    print(select_algorithm(sys.argv[1]))
