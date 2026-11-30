"""Reproduce the three-budget, three-seed CPU comparison and the final tables."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import argparse
import os
from pathlib import Path
import subprocess
import sys

from data_processing import load_scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data.npy"))
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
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
    cases = product((1000, 2500, 5000), (42, 43, 44))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_case, cases))
    for seed in (42, 43, 44):
        subprocess.run([*base, "--output", str(runs / f"pde_ablation_b1000_seed{seed}"),
                        "--budget", "1000", "--batch-size", "1000", "--seed", str(seed),
                        "--models", "PINN", "--pde-weight", "0"], check=True, env=env)
    subprocess.run([sys.executable, str(root / "summarize_results.py"), "--data", str(args.data),
                    "--runs", str(runs), "--output", str(args.out / "analysis")], check=True, env=env)


if __name__ == "__main__":
    main()
