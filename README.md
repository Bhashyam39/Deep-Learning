# Inconel 718 thermal interpolation

This project predicts temperature at withheld times from a finite-element simulation of one laser scan on an Inconel 718 plate. It compares a mean baseline, ridge regression, a coordinate MLP, a physics-informed neural network (PINN), fixed-weight graph interpolation (Graph-IDW), and a spatiotemporal graph neural network (ST-GNN).

## Code layout

| File | Purpose |
|---|---|
| `data_processing.py` | Download or load the FEM data, validate the mesh and time snapshots, sample training labels, and normalize inputs |
| `models/coordinate.py` | Coordinate MLP architecture shared by the MLP and PINN |
| `models/pinn.py` | Heat equation, initial-condition, and boundary losses for PINN training |
| `models/st_gnn.py` | Spatiotemporal graph network |
| `models/baselines.py` | Mean, ridge, and fixed-weight graph predictions |
| `graph_data.py` | Build graph neighborhoods using sampled training observations |
| `train.py` | Fit models, select by validation error, and save checkpoints and training metrics |
| `evaluate.py` | Score a saved run on validation or test snapshots |
| `infer_snapshot.py` | Run inference at a selected time and export temperatures |
| `inference.py` | Shared checkpoint loading and batched prediction |
| `metrics.py` and `run_outputs.py` | Error metrics, CSV output, and plots |
| `reproduce.py` and `summarize_results.py` | Run the full experiment, aggregate the seeds, and produce the report diagnostics |
| `results/test_summary.csv` | Summary of the completed CPU benchmark |

## Install

Run the commands from the folder containing this README. Use Python 3.11 or later.

```powershell
python -m pip install -r requirements.txt
```

For the CPU environment used in the report, install PyTorch 2.7.1 before installing the requirements.

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 1. Prepare the data

```powershell
python data_processing.py --data data.npy --download
```

This downloads the published NumPy file if it is missing, verifies its checksum, and validates 31 snapshots with 88,939 nodes each. The data come from Lee and Jeong's [MaterialAgnosticTempPred](https://github.com/hsleecri/MaterialAgnosticTempPred) repository at `FEM_data/Inconel718_(8220,435,11.4)/data/data.npy`. You can also pass a local CSV export using the columns `x_mm, y_mm, z_mm, time_s, temperature_K`. Use the full path in place of `data.npy` in each command and omit `--download` for CSV inputs. Use the same dataset file for training and scoring so checkpoint validation can match its checksum.

## 2. Train

Run a short five-epoch check for all six models.

```powershell
python train.py --data data.npy --output runs/quick --budget 1000 --batch-size 1000 --epochs 5 --eval-every 5 --threads 1 --device cpu
```

Train the report's seed-42 reference run. The saved models use validation-selected checkpoints.

```powershell
python train.py --data data.npy --output runs/b5000_seed42 --budget 5000 --batch-size 5000 --seed 42 --epochs 120 --eval-every 10 --patience 30 --threads 1 --device cpu --plots
```

Use `--models MLP PINN ST-GNN` to fit a subset or `--device auto` to use CUDA when available. Each run writes a settings and metrics file, fitted coefficients for ridge, and weights for the neural models trained. Give each new run a fresh output directory.

## 3. Evaluate a saved run

```powershell
python evaluate.py --data data.npy --run-dir runs/b5000_seed42 --split both --output evaluation/reference
```

This writes overall RMSE and MAE, heated-node errors, relative L2 error, and peak-temperature errors to CSV and JSON. Use `--split validation` during development. Evaluation reads saved weights and coefficients. If you use an earlier project run that saved only ridge's regularization weight, the evaluator reconstructs the same ridge coefficients from its recorded training subset.

## 4. Run inference on one snapshot

```powershell
python infer_snapshot.py --data data.npy --run-dir runs/b5000_seed42 --time 1.5 --output demo_output
```

This produces a CSV with coordinates, time, and model temperatures in kelvin for all nodes at the held-out 1.5 s snapshot. The default demo also writes error scores and temperature maps. Add `--predictions-only` to export just the CSV or `--models ST-GNN` to select one model. The ST-GNN reconstructs its graph from sampled training observations at the surrounding times.

## Reproduce the report

```powershell
python reproduce.py --data data.npy --out reproduced --jobs 1
```

The reproduction script runs three seeds at three label budgets, then runs the validation-only PDE loss ablation and produces the summary tables and plots. The model comparison applies to interpolation within this simulated scan. Raw data, checkpoints, run directories, and local credentials belong outside the commit.

## Attribution

Lee and Jeong supplied the FEM dataset and simulation setup through [MaterialAgnosticTempPred](https://github.com/hsleecri/MaterialAgnosticTempPred) and their [2026 paper](https://doi.org/10.1016/j.addma.2026.105289). The physics loss follows the general [PINN approach](https://doi.org/10.1016/j.jcp.2018.10.045), and the graph model uses neighborhood message passing as in [graph-based simulation methods](https://openreview.net/forum?id=roNqYL0_XP). The project integrates PyTorch, NumPy, SciPy, and Matplotlib.
