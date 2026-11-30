"""Evaluate saved models on the project's reserved snapshot splits."""
import argparse
import json
from pathlib import Path

import torch

from data_processing import TEST, VALID
from inference import predict_run, resolve_device
from metrics import measure
from models import MODELS
from run_outputs import write_csv

SPLITS = {"validation": VALID, "test": TEST}


def evaluate_run(data_path, run_dir, output, splits, device, models=None):
    times = tuple(dict.fromkeys(i for split in splits for i in SPLITS[split]))
    _, temperatures, fields, settings = predict_run(data_path, run_dir, times, device, models)
    report = {"settings": settings, "evaluation_device": str(device), "models": {}}
    rows = []
    for name, predictions in fields.items():
        scores = {split: measure(temperatures, {i: predictions[i] for i in SPLITS[split]}) for split in splits}
        report["models"][name] = scores
        for split, score in scores.items():
            rows.append({
                "model": name, "split": split,
                "budget_per_snapshot": settings["labels_per_training_snapshot"], "seed": settings["seed"],
                "overall_RMSE_K": score["overall"]["rmse_K"], "overall_MAE_K": score["overall"]["mae_K"],
                "relative_L2": score["overall"]["relative_L2"], "heated_RMSE_K": score["heated"]["rmse_K"],
                "heated_MAE_K": score["heated"]["mae_K"], "mean_peak_error_K": score["mean_peak_error_K"],
            })
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(output / "metrics.csv", rows)
    for row in rows:
        print(f"{row['model']:9} {row['split']:10} RMSE {row['overall_RMSE_K']:7.2f} K")
    print(f"Wrote {output / 'metrics.csv'}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data.npy"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test", "both"), default="test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--models", nargs="+", choices=MODELS)
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    splits = tuple(SPLITS) if args.split == "both" else (args.split,)
    evaluate_run(args.data, args.run_dir, args.output, splits, resolve_device(args.device), args.models)


if __name__ == "__main__":
    main()
