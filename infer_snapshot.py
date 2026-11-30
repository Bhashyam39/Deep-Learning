"""Reconstruct a held-out frame and export the model predictions in kelvin."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_processing import TEST, VALID
from inference import predict_run, resolve_device
from metrics import measure
from models import MODELS, NEURAL_MODELS
from run_outputs import save_hotspot_map, save_maps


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
