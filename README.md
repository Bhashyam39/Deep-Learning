# Inconel 718 thermal interpolation

Predict temperatures at withheld times in one finite-element simulation of a laser scan. The comparison includes the mean, ridge, MLP, PINN, Graph-IDW, and ST-GNN.

## Run the project

Use Python 3.11+ from this folder. The following commands install dependencies, download the data, train all six models for five epochs, score the saved models, and reconstruct a held-out frame.

```powershell
python -m pip install -r requirements.txt
python data_processing.py --data data.npy --download
python train.py --data data.npy --output runs/quick --quick --threads 1 --device cpu
python evaluate.py --data data.npy --run-dir runs/quick --split validation --output evaluation/quick
python infer_snapshot.py --data data.npy --run-dir runs/quick --time 1.5 --output demo_output
```

Use a fresh output folder for each run. Evaluation writes metrics in CSV and JSON. Inference writes predictions in kelvin and compares them with the reference in a plot. Use `--predictions-only` to export just the prediction CSV. The MLP and PINN share a coordinate architecture and use distinct training objectives.

To reproduce the report's CPU environment, install PyTorch 2.7.1 before installing the requirements.

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

### Data

The published array comes from Lee and Jeong's [MaterialAgnosticTempPred repository](https://github.com/hsleecri/MaterialAgnosticTempPred) at `FEM_data/Inconel718_(8220,435,11.4)/data/data.npy`. The loader checks its checksum and the mesh of 88,939 nodes across 31 snapshots. A local CSV export with coordinates in mm, time in seconds, and temperature in kelvin is also supported. Pass the same file to the training, evaluation, and inference commands.

## Reproduce the report

```powershell
python reproduce.py --data data.npy --out reproduced
```

This runs three label budgets across three seeds, the validation-only PINN ablation, and the report analysis. It creates `reproduced/runs` and `reproduced/analysis`. To regenerate plots and summary tables from existing run folders, use:

```powershell
python reproduce.py --data data.npy --runs reproduced/runs --out analysis
```

For the seed-42 demonstration figures from the report budget, use the checkpoints in `reproduced/runs/b5000_seed42`. During development, use `evaluate.py --split validation`. Keep raw data, model weights, and generated run folders local.

## Code layout

| File | Purpose |
|---|---|
| `data_processing.py` | Load, validate, sample, and normalize the data |
| `models/` | Reusable architectures, baselines, graph preparation, and PINN losses |
| `train.py` | Fit models and save validation-selected checkpoints |
| `evaluate.py` | Score a saved run on validation or test |
| `infer_snapshot.py` | Shared model prediction, checkpoint loading, and single-frame export |
| `metrics.py` | Shared scoring, CSV output, and plots |
| `reproduce.py` | Run benchmarks or summarize existing runs |

The project uses PyTorch, NumPy, SciPy, and Matplotlib. Sources include the [simulation setup and data paper](https://doi.org/10.1016/j.addma.2026.105289), the [PINN method](https://doi.org/10.1016/j.jcp.2018.10.045), and [graph-based simulation](https://openreview.net/forum?id=roNqYL0_XP).
