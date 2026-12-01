"""Load saved models, predict withheld temperatures, and export a snapshot."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_processing import TEST, VALID, coordinates, inverse_scale, load_scan, split_labels
from metrics import measure, save_hotspot_map, save_maps
from models import GRAPH_MODELS, MODELS, NEURAL_MODELS
from models.baselines import predict_graph_idw, predict_mean, predict_ridge, ridge_fit
from models.st_gnn import GraphContext, graph_inputs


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


def predict_model(name, fitted, frames, scaling, device, context=None):
    """Run any fitted model over normalized query frames and return kelvin."""
    if name == "Mean":
        return predict_mean(frames, scaling[0])
    if name == "Ridge":
        return predict_ridge(frames, *fitted)
    if name == "Graph-IDW":
        return predict_graph_idw(context, scaling)
    return neural_predict(fitted, frames, scaling, device, context if name == "ST-GNN" else None)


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
    if GRAPH_MODELS.intersection(names):
        graph = GraphContext(xyz, temperatures, selected, scaling)
        context = graph_inputs(graph, frames)

    fitted = {}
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
            fitted[name] = model
        elif name == "Ridge":
            saved = saved_models[name]
            if "coefficients" in saved:
                coefficients, intercept = np.array(saved["coefficients"]), saved["intercept"]
            else:
                # Older runs stored alpha but omitted coefficients. Recover the fixed-alpha fit.
                coefficients, intercept = next((a, b) for alpha, a, b in ridge_fit(x, y)
                                               if alpha == saved["alpha"])
            fitted[name] = coefficients, intercept
    fields = {name: predict_model(name, fitted.get(name), frames, scaling, device, context) for name in names}
    return xyz, temperatures, fields, settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data.npy"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--time", type=float, choices=sorted({i / 10 for i in TEST + VALID}), default=1.5)
    parser.add_argument("--output", type=Path, default=Path("demo_output"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=tuple(NEURAL_MODELS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--predictions-only", action="store_true", help="Export prediction CSV without scoring or plots.")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    frame_id = round(args.time * 10)
    xyz, temperatures, fields, settings = predict_run(
        args.data, args.run_dir, (frame_id,), resolve_device(args.device), args.models,
    )
    predictions = {name: values[frame_id] for name, values in fields.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    columns = [xyz, np.full(len(xyz), args.time), *predictions.values()]
    headers = ["x_mm", "y_mm", "z_mm", "time_s", *(f"{name}_K" for name in predictions)]
    path = args.output / "predictions.csv"
    np.savetxt(path, np.column_stack(columns), delimiter=",", header=",".join(headers), comments="", fmt="%.9g")
    print(f"Reconstructed held-out t = {args.time:.1f} s at {len(xyz):,} nodes")
    budget, seed = settings["labels_per_training_snapshot"], settings["seed"]
    print(f"Checkpoints: seed {seed}, {budget:,} labels per training snapshot")
    print(f"Wrote {path}")
    if args.predictions_only:
        return

    scores = {name: measure(temperatures, values) for name, values in fields.items()}
    (args.output / "snapshot_metrics.json").write_text(
        json.dumps({"time_s": args.time, "budget_per_snapshot": budget, "seed": seed, "models": scores},
                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    reference = temperatures[frame_id]
    save_maps(args.output, xyz, reference, predictions, args.time)
    if frame_id == 15 and set(predictions) == set(NEURAL_MODELS):
        save_hotspot_map(args.output, xyz, reference, predictions)

    print(f"\n{'Model':<10}{'Field RMSE (K)':>15}{'Peak error (K)':>16}")
    for name, result in scores.items():
        print(f"{name:<10}{result['overall']['rmse_K']:>15.2f}{result['mean_peak_error_K']:>16.2f}")


if __name__ == "__main__":
    main()
