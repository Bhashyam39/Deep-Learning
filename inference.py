"""Load a saved run and predict temperatures at withheld times."""
import json
from pathlib import Path

import numpy as np
import torch

from data_processing import coordinates, inverse_scale, load_scan, split_labels
from graph_data import GraphContext, graph_inputs
from models import MODELS, NEURAL_MODELS
from models.baselines import predict_graph_idw, predict_mean, predict_ridge, ridge_fit


@torch.no_grad()
def neural_predict(model, frames, scaling, device, context=None):
    model.eval()
    predictions = {}
    for i, frame in frames.items():
        batches = []
        features = [frame] if context is None else [frame, *context[i]]
        for start in range(0, len(frame), 8192):
            inputs = [torch.from_numpy(a[start:start + 8192]).to(device) for a in features]
            batches.append(model(*inputs).cpu().numpy().ravel())
        predictions[i] = inverse_scale(np.concatenate(batches), scaling)
    return predictions


def resolve_device(requested):
    """Resolve the requested PyTorch device and give a clear error for missing CUDA."""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Choose --device auto or --device cpu.")
    return torch.device(requested)


def predict_run(data_path, run_dir, time_ids, device, models=None):
    """Load an existing run and return its fields in kelvin at the requested snapshot indices."""
    run_dir = Path(run_dir)
    record = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    settings = record["settings"]
    saved_models = record["models"]
    names = tuple(models) if models is not None else tuple(name for name in MODELS if name in saved_models)
    if not names or set(names).difference(saved_models):
        raise ValueError(f"Choose models from the saved run: {', '.join(saved_models)}.")
    xyz, temperatures, digest = load_scan(data_path)
    if digest != settings["source_sha256"]:
        raise ValueError("The dataset differs from the saved run. Use the same file used during training.")
    seed, budget = settings["seed"], settings["labels_per_training_snapshot"]
    selected, x, y, scaling = split_labels(xyz, temperatures, budget, seed)
    if "scaling" in settings and not np.allclose(settings["scaling"], scaling, rtol=1e-7, atol=0):
        raise ValueError("The saved temperature scaling and reconstructed training split differ.")
    frames = {i: coordinates(xyz, i) for i in time_ids}
    if not frames:
        raise ValueError("Select at least one snapshot.")
    context = None
    if set(names) & {"Graph-IDW", "ST-GNN"}:
        graph = GraphContext(xyz, temperatures, selected, scaling)
        context = graph_inputs(graph, frames)

    fields = {}
    for name in names:
        if name in NEURAL_MODELS:
            path = run_dir / f"{name.lower()}.pt"
            checkpoint = torch.load(path, map_location=device, weights_only=True)
            actual = tuple(checkpoint[field] for field in ("model", "budget", "seed", "source_sha256"))
            if actual != (name, budget, seed, digest) or not np.allclose(checkpoint["scaling"], scaling,
                                                                        rtol=1e-7, atol=0):
                raise ValueError(f"Checkpoint {path.name} does not match the saved run.")
            model = NEURAL_MODELS[name]().to(device)
            model.load_state_dict(checkpoint["state_dict"])
            fields[name] = neural_predict(model, frames, scaling, device, context if name == "ST-GNN" else None)
        elif name == "Mean":
            fields[name] = predict_mean(frames, scaling[0])
        elif name == "Ridge":
            saved = saved_models[name]
            if "coefficients" in saved:
                coefficients, intercept = np.array(saved["coefficients"]), saved["intercept"]
            else:
                # Older runs stored alpha but omitted coefficients. Recover the fixed-alpha fit.
                coefficients, intercept = next((a, b) for alpha, a, b in ridge_fit(x, y)
                                               if alpha == saved["alpha"])
            fields[name] = predict_ridge(frames, coefficients, intercept)
        elif name == "Graph-IDW":
            fields[name] = predict_graph_idw(context, scaling)
    return xyz, temperatures, fields, settings
