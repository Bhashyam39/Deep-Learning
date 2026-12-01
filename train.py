"""Fit the models, select checkpoints on validation, and save training results."""
import argparse
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from data_processing import HOT, TEST, TRAIN, VALID, coordinates, load_scan, split_labels
from infer_snapshot import neural_predict, predict_model, resolve_device
from metrics import measure, metric_row, save_learning_curves, save_maps, write_csv
from models import GRAPH_MODELS, MODELS, NEURAL_MODELS
from models.baselines import predict_ridge, ridge_fit
from models.pinn import physics_losses
from models.st_gnn import GraphContext, graph_inputs


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_neural(name, args, x, y, scaling, temperatures, frames, graph, graph_train, device):
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cpu_rng = torch.Generator().manual_seed(args.seed)
    phy_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    model = NEURAL_MODELS[name]().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scaled_y = torch.from_numpy(((y - scaling[0]) / scaling[1]).reshape(-1, 1)).to(device)
    features = [torch.from_numpy(a).to(device) for a in ([x] if graph_train is None else [x, *graph_train])]
    physics = SimpleNamespace(physics_points=128, initial_points=64, boundary_points=64,
                              boundary_model=args.boundary_model)
    best_rmse = float("inf")
    best_epoch = 0
    best_model = None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        values = torch.zeros(4, device=device)
        for batch in torch.randperm(len(y), generator=cpu_rng).split(args.batch_size):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(*(a[batch] for a in features))
            data_loss = (pred - scaled_y[batch]).square().mean()
            loss = data_loss
            values[0] += data_loss.detach() * len(batch)
            if name == "PINN":
                pde, initial, boundary = physics_losses(model, *scaling, physics, device, phy_rng)
                loss = loss + args.pde_weight * pde + 0.1 * initial + 0.01 * boundary
                values[1:] += torch.stack((pde, initial, boundary)).detach() * len(batch)
            loss.backward()
            optimizer.step()
        current = (values / len(y)).tolist()
        if not np.isfinite(current).all():
            raise ValueError(f"Non-finite loss for {name} at epoch {epoch}.")
        row = {"epoch": epoch, "data_loss": current[0]}
        if name == "PINN":
            row.update(zip(("pde_loss", "initial_loss", "boundary_loss"), current[1:]))
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            predictions = neural_predict(model, frames, scaling, device, graph)
            result = measure(temperatures, predictions)
            rmse = result["overall"]["rmse_K"]
            row.update(val_RMSE_K=rmse, val_heated_RMSE_K=result["heated"]["rmse_K"])
            if rmse < best_rmse:
                best_model = copy.deepcopy(model.state_dict())
                best_validation = result
                best_rmse, best_epoch = rmse, epoch
            print(f"{name:7} epoch {epoch:3} | val RMSE {rmse:7.2f} K | "
                  f"heated RMSE {row['val_heated_RMSE_K']:7.2f} K", flush=True)
        history.append(row)
        if epoch - best_epoch >= args.patience:
            break
    synchronize(device)
    train_seconds = time.perf_counter() - started
    model.load_state_dict(best_model)
    metadata = {
        "best_epoch": best_epoch, "epochs_completed": epoch, "validation": best_validation,
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds_with_validation": train_seconds,
        "peak_gpu_MB": torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else None,
    }
    return model, metadata, history


def select_ridge(x, y, temperatures, validation_frames):
    started = time.perf_counter()
    best = float("inf")
    for alpha, coefficients, intercept in ridge_fit(x, y):
        score = measure(temperatures, predict_ridge(validation_frames, coefficients, intercept))
        rmse = score["overall"]["rmse_K"]
        if rmse < best:
            best = rmse
            fitted = coefficients, intercept
            metadata = {"alpha": alpha, "coefficients": coefficients.tolist(), "intercept": intercept,
                        "validation": score}
    metadata.update(parameters=5, training_seconds_with_validation=time.perf_counter() - started)
    return fitted, metadata


def run(args):
    if not 4 <= args.budget <= 88939 or min(args.epochs, args.batch_size, args.eval_every,
                                          args.patience, args.threads) < 1:
        raise ValueError("Use a label budget of 4–88,939 and positive training controls.")
    if not np.isfinite(args.pde_weight) or args.pde_weight < 0:
        raise ValueError("Use a finite, nonnegative PDE weight.")
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    xyz, temperatures, source_sha256 = load_scan(args.data, args.download)
    selected, x, y, scaling = split_labels(xyz, temperatures, args.budget, args.seed)
    sample_raw = np.concatenate([xyz[idx] for idx in selected.values()])
    bottom_deviation = float(np.max(np.abs(y[sample_raw[:, 2] == 0] - 300), initial=0.0))
    if args.boundary_model == "paper" and bottom_deviation > 1:
        raise ValueError("Sampled bottom data conflict with the 300 K constraint.")
    args.output.mkdir(parents=True, exist_ok=False)
    val = {i: coordinates(xyz, i) for i in VALID}
    print(f"{device} | {len(y):,} training labels | seed {args.seed} | "
          f"bottom maximum deviation from 300 K: {bottom_deviation:.6f} K", flush=True)
    results = {
        "settings": {
            "seed": args.seed, "labels_per_training_snapshot": args.budget, "device": str(device),
            "threads": args.threads, "source_sha256": source_sha256,
            "source_file": args.data.name, "scaling": scaling,
            "train_time_s": [i / 10 for i in TRAIN], "validation_time_s": [i / 10 for i in VALID],
            "test_time_s": [i / 10 for i in TEST], "epochs_limit": args.epochs,
            "batch_size": args.batch_size, "eval_every": args.eval_every, "patience_epochs": args.patience,
            "pinn_boundary_model": args.boundary_model, "pinn_weights": [1, args.pde_weight, .1, .01],
            "pinn_points_per_step_pde_initial_per_face": [128, 64, 64],
            "training_bottom_max_deviation_K": bottom_deviation, "heated_threshold_K": HOT,
            "numpy": np.__version__, "torch": str(torch.__version__),
        },
        "models": {},
    }
    chosen = set(args.models)
    graph = None
    validation_graph = training_graph = None
    if chosen & GRAPH_MODELS:
        started = time.perf_counter()
        graph = GraphContext(xyz, temperatures, selected, scaling)
        validation_graph = graph_inputs(graph, VALID)
        if "ST-GNN" in chosen:
            training_graph = graph_inputs(graph, TRAIN, selected)
        results["settings"]["graph_train_validation_setup_seconds"] = time.perf_counter() - started

    fitted, histories = {}, {}
    for name in ("Mean", "Ridge", "Graph-IDW", *NEURAL_MODELS):
        if name not in chosen:
            continue
        if name == "Ridge":
            model, metadata = select_ridge(x, y, temperatures, val)
        elif name in NEURAL_MODELS:
            use_graph = name == "ST-GNN"
            model, metadata, history = train_neural(
                name, args, x, y, scaling, temperatures, val,
                validation_graph if use_graph else None, training_graph if use_graph else None, device,
            )
            histories[name] = history
            torch.save({"model": name, "state_dict": model.state_dict(), "scaling": scaling,
                        "budget": args.budget, "seed": args.seed, "source_sha256": source_sha256},
                       args.output / f"{name.lower()}.pt")
            write_csv(args.output / f"{name.lower()}_history.csv", history)
        else:
            model = None
            predictions = predict_model(name, model, val, scaling, device, validation_graph)
            metadata = {"parameters": int(name == "Mean"), "training_seconds_with_validation": 0.0,
                        "validation": measure(temperatures, predictions)}
        fitted[name] = model
        results["models"][name] = metadata
    if args.test:
        test_coordinates = {i: coordinates(xyz, i) for i in TEST}
        test_context = None
        if graph is not None:
            now = time.perf_counter()
            test_context = graph_inputs(graph, TEST)
            results["settings"]["graph_test_setup_seconds"] = time.perf_counter() - now
        to_plot = {}
        for name, model in fitted.items():
            started = time.perf_counter()
            predictions = predict_model(name, model, test_coordinates, scaling, device, test_context)
            results["models"][name]["test_prediction_seconds"] = time.perf_counter() - started
            results["models"][name]["test"] = measure(temperatures, predictions)
            to_plot[name] = predictions[15]
        if args.plots:
            save_maps(args.output, xyz, temperatures[15], to_plot)
    rows = []
    for name, result in results["models"].items():
        for split in ("validation", "test"):
            if split in result:
                row = metric_row(name, split, result[split], results["settings"])
                row.update(train_s_with_val=result["training_seconds_with_validation"],
                           test_prediction_s=result.get("test_prediction_seconds"),
                           parameters=result["parameters"])
                rows.append(row)
    write_csv(args.output / "metrics.csv", rows)
    if args.plots:
        save_learning_curves(args.output, histories)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    for row in rows:
        print(f"{row['model']:9} {row['split']:10} RMSE {row['overall_RMSE_K']:7.2f} K | "
              f"heated {row['heated_RMSE_K']:7.2f} K", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data.npy"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Default to five epochs and batches of 1,000.")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--boundary-model", choices=("paper", "repository"), default="paper")
    parser.add_argument("--pde-weight", type=float, default=0.01)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--test", action="store_true", help="Evaluate frozen models on the five reserved times.")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 5 if args.quick else 75
    if args.batch_size is None:
        args.batch_size = 1000 if args.quick else 2048
    run(args)


if __name__ == "__main__":
    main()
