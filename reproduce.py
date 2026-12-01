"""Run the three-budget benchmark or summarize existing runs."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from data_processing import TEST, VALID, coordinates, load_scan, split_labels
from infer_snapshot import predict_model
from metrics import save_hotspot_map, write_csv
from models import GRAPH_MODELS, MODELS, NEURAL_MODELS
from models.baselines import ridge_fit
from models.pinn import pde_residual
from models.st_gnn import GraphContext, graph_inputs


BUDGETS = (1000, 2500, 5000)
SEEDS = (42, 43, 44)
SOLIDUS_K = 1533.15
SCORES = ("overall_RMSE_K", "overall_MAE_K", "relative_L2", "heated_RMSE_K",
          "heated_MAE_K", "mean_peak_error_K", "train_s_with_val", "test_prediction_s")


def aggregate(root, output):
    rows, per_snapshot = [], []
    for budget in BUDGETS:
        for seed in SEEDS:
            folder = root / f"b{budget}_seed{seed}"
            with (folder / "metrics.csv").open(newline="") as stream:
                rows.extend(csv.DictReader(stream))
            report = json.loads((folder / "metrics.json").read_text())
            for model in MODELS:
                for time, values in report["models"][model]["test"]["per_snapshot"].items():
                    per_snapshot.append({"model": model, "seed": seed,
                                         "budget_per_snapshot": budget, "time_s": time,
                                         "overall_RMSE_K": values["overall"]["rmse_K"],
                                         "heated_RMSE_K": values["heated"]["rmse_K"],
                                         "heated_count": values["heated"]["count"],
                                         "reference_peak_K": values["reference_peak_K"],
                                         "predicted_peak_K": values["predicted_peak_K"],
                                         "peak_absolute_error_K": values["peak_absolute_error_K"]})
    write_csv(output / "all_runs.csv", rows)
    write_csv(output / "per_snapshot_test.csv", per_snapshot)
    summary = []
    for budget in BUDGETS:
        for model in MODELS:
            selected = [r for r in rows if r["model"] == model and r["split"] == "test"
                        and int(r["budget_per_snapshot"]) == budget]
            if sorted(int(r["seed"]) for r in selected) != list(SEEDS):
                raise ValueError(f"Expected exactly one test result per seed for {model} at {budget}.")
            entry = {"model": model, "budget_per_snapshot": budget, "seeds": len(selected)}
            for score in SCORES:
                values = np.array([float(r[score]) for r in selected])
                entry[score + "_mean"] = float(values.mean())
                entry[score + "_sample_sd"] = float(values.std(ddof=1))
            summary.append(entry)
    write_csv(output / "test_summary.csv", summary)
    return summary


def save_plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Mean": "#7c8493", "Ridge": "#9d774d", "MLP": "#12558d", "PINN": "#943d64",
              "Graph-IDW": "#639a81", "ST-GNN": "#077d61"}
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.2), layout="constrained")
    for ax, key, title in zip(axes, ("overall_RMSE_K", "heated_RMSE_K"),
                              ("All 444,695 test nodes", "Test nodes at or above 1,000 K")):
        for name in MODELS:
            group = [r for r in summary if r["model"] == name]
            ax.errorbar([r["budget_per_snapshot"] for r in group],
                        [r[key + "_mean"] for r in group],
                        yerr=[r[key + "_sample_sd"] for r in group], marker="o", capsize=3,
                        label=name, color=colors[name], linestyle="--" if name == "Graph-IDW" else "-")
        ax.set(title=title, xlabel="Labeled nodes per training snapshot", ylabel="Test RMSE (K)")
        ax.set_xticks(BUDGETS)
        ax.grid(axis="y", alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=6, frameon=False)
    fig.savefig(output / "test_rmse_by_label_budget.png", dpi=190)
    plt.close(fig)


def summarize_ablation(root, output):
    rows = []
    for seed in SEEDS:
        for case in (f"b1000_seed{seed}", f"pde_ablation_b1000_seed{seed}"):
            report = json.loads((root / case / "metrics.json").read_text())
            model = report["models"]["PINN"]
            validation = model["validation"]
            rows.append({"seed": seed, "pde_weight": report["settings"]["pinn_weights"][1],
                         "best_epoch": model["best_epoch"],
                         "val_RMSE_K": validation["overall"]["rmse_K"],
                         "val_heated_RMSE_K": validation["heated"]["rmse_K"]})
    write_csv(output / "pde_ablation_validation.csv", rows)


def read_checkpoint(root, budget, seed, name):
    path = root / f"b{budget}_seed{seed}" / f"{name.lower()}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = NEURAL_MODELS[name]()
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint["scaling"]


def region_extent(xyz, mask):
    if not mask.any():
        return None, None
    y_width = np.ptp(xyz[mask, 1])
    depth = xyz[:, 2].max() - xyz[mask, 2].min()
    return float(y_width), float(depth)


def explore_threshold(root, output, xyz, temperatures):
    budget, seed = 5000, 42
    device = torch.device("cpu")
    chosen, x, y, scaling = split_labels(xyz, temperatures, budget, seed)
    frames = {i: coordinates(xyz, i) for i in TEST}
    graph = GraphContext(xyz, temperatures, chosen, scaling)
    began = perf_counter()
    context = graph_inputs(graph, TEST)
    graph_build_seconds = perf_counter() - began
    graph_bytes = sum(edge.nbytes + weight.nbytes for edge, weight in context.values())
    report = json.loads((root / "b5000_seed42" / "metrics.json").read_text())
    alpha = report["models"]["Ridge"]["alpha"]
    a, b = next((a, b) for value, a, b in ridge_fit(x, y) if value == alpha)
    fitted = {"Ridge": (a, b)}
    for name in NEURAL_MODELS:
        fitted[name], checkpoint_scaling = read_checkpoint(root, budget, seed, name)
        np.testing.assert_allclose(checkpoint_scaling, scaling)
    out, costs = [], []
    hotspot = {}
    for model in MODELS:
        started = perf_counter()
        pred = predict_model(model, fitted.get(model), frames, scaling, device, context)
        seconds = perf_counter() - started
        if model in {"MLP", "PINN", "ST-GNN"}:
            hotspot[model] = pred[15]
        graph_model = model in GRAPH_MODELS
        costs.append({"model": model, "budget_per_snapshot": budget, "seed": seed,
                      "prediction_s": seconds, "shared_graph_test_setup_s": graph_build_seconds if graph_model else 0,
                      "graph_test_input_MiB": graph_bytes / 2**20 if graph_model else 0})
        for i in TEST:
            truth = temperatures[i] >= SOLIDUS_K
            inferred = pred[i] >= SOLIDUS_K
            union = np.count_nonzero(truth | inferred)
            tw, td = region_extent(xyz, truth)
            pw, pd = region_extent(xyz, inferred)
            out.append({
                "model": model, "time_s": i / 10, "threshold_K": SOLIDUS_K,
                "reference_count": np.count_nonzero(truth), "predicted_count": np.count_nonzero(inferred),
                "node_IoU": np.count_nonzero(truth & inferred) / union if union else None,
                "reference_width_y_mm": tw, "predicted_width_y_mm": pw,
                "width_absolute_error_mm": abs(tw - pw) if tw is not None and pw is not None else None,
                "reference_depth_mm": td, "predicted_depth_mm": pd,
                "depth_absolute_error_mm": abs(td - pd) if td is not None and pd is not None else None,
            })
    save_hotspot_map(output, xyz, temperatures[15], hotspot)
    write_csv(output / "exploratory_solidus_test.csv", out)
    write_csv(output / "cpu_inference_cost_seed42.csv", costs)


def physics_diagnostic(root, output):
    generator = torch.Generator().manual_seed(90210)
    interior = torch.rand((4096, 3), generator=generator)
    time_choices = torch.tensor(VALID)[torch.randint(len(VALID), (4096,), generator=generator)]
    time = time_choices / 30.0
    near_laser = interior.clone()
    offsets = torch.randn((4096, 3), generator=generator)
    near_laser[:, 0] = ((5 + 30 * time + 1.5 * offsets[:, 0]) / 40).clamp(1e-6, 1 - 1e-6)
    near_laser[:, 1] = ((5 + 1.5 * offsets[:, 1]) / 10).clamp(1e-6, 1 - 1e-6)
    near_laser[:, 2] = (1 - (1.5 * offsets[:, 2].abs()) / 6).clamp(1e-6, 1 - 1e-6)
    rows = []
    for budget in BUDGETS:
        for seed in SEEDS:
            for name in ("MLP", "PINN"):
                model, _ = read_checkpoint(root, budget, seed, name)
                for region, xyz in (("uniform interior", interior), ("near-laser interior", near_laser)):
                    x = torch.column_stack((xyz, time))
                    rms = pde_residual(model, x).detach().square().mean().sqrt().item()
                    rows.append({"model": name, "seed": seed, "budget_per_snapshot": budget,
                                 "region": region, "n": len(x), "dimensionless_PDE_residual_RMS": rms})
    write_csv(output / "validation_time_physics_residual.csv", rows)


def summarize(data_path, runs, output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    summary = aggregate(runs, output)
    save_plot(summary, output)
    summarize_ablation(runs, output)
    xyz, temperatures, _ = load_scan(data_path)
    explore_threshold(runs, output, xyz, temperatures)
    physics_diagnostic(runs, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data.npy"))
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--runs", type=Path, help="Summarize this existing runs folder.")
    args = parser.parse_args()
    if args.runs is not None:
        summarize(args.data, args.runs, args.out)
        return
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    load_scan(args.data, download=True)
    root = Path(__file__).resolve().parent
    runs = args.out / "runs"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    base = [sys.executable, "-u", str(root / "train.py"), "--data", str(args.data),
            "--device", "cpu", "--threads", "1", "--epochs", "120", "--eval-every", "10",
            "--patience", "30"]
    def run_case(case):
        budget, seed = case
        name = f"b{budget}_seed{seed}"
        command = [*base, "--output", str(runs / name), "--budget", str(budget),
                   "--batch-size", str(budget), "--seed", str(seed), "--test"]
        if seed == 42:
            command.append("--plots")
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"Completed {name}", flush=True)
    cases = product(BUDGETS, SEEDS)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_case, cases))
    for seed in SEEDS:
        subprocess.run([*base, "--output", str(runs / f"pde_ablation_b1000_seed{seed}"),
                        "--budget", "1000", "--batch-size", "1000", "--seed", str(seed),
                        "--models", "PINN", "--pde-weight", "0"], check=True, env=env)
    summarize(args.data, runs, args.out / "analysis")


if __name__ == "__main__":
    main()
