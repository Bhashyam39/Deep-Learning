"""Score temperature fields and write benchmark CSVs and plots."""
import csv
import numpy as np

from data_processing import HOT


def errors(y, p):
    if not len(y):
        return {"count": 0, "mae_K": None, "rmse_K": None, "relative_L2": None}
    e = p.astype(np.float64) - y
    return {
        "count": len(y),
        "mae_K": float(np.abs(e).mean()),
        "rmse_K": float(np.sqrt(np.mean(e**2))),
        "relative_L2": float(np.sqrt(np.sum(e**2) / np.sum(y.astype(np.float64)**2))),
    }


def measure(temperatures, predictions):
    times = list(predictions)
    y = temperatures[times].reshape(-1)
    p = np.concatenate(list(predictions.values()))
    hot = y >= HOT
    if not np.isfinite(p).all():
        raise ValueError("Model produced non-finite predictions.")
    by_time = {}
    for i in times:
        truth = temperatures[i]
        pred = predictions[i]
        warm = truth >= HOT
        by_time[str(i / 10)] = {
            "overall": errors(truth, pred),
            "heated": errors(truth[warm], pred[warm]),
            "reference_peak_K": float(truth.max()),
            "predicted_peak_K": float(pred.max()),
            "peak_absolute_error_K": float(abs(pred.max() - truth.max())),
        }
    return {
        "overall": errors(y, p),
        "heated": errors(y[hot], p[hot]),
        "mean_peak_error_K": float(np.mean([m["peak_absolute_error_K"] for m in by_time.values()])),
        "per_snapshot": by_time,
    }


def metric_row(name, split, scores, settings):
    overall, heated = scores["overall"], scores["heated"]
    return {
        "model": name, "split": split, "budget_per_snapshot": settings["labels_per_training_snapshot"],
        "seed": settings["seed"], "overall_RMSE_K": overall["rmse_K"], "overall_MAE_K": overall["mae_K"],
        "relative_L2": overall["relative_L2"], "heated_RMSE_K": heated["rmse_K"],
        "heated_MAE_K": heated["mae_K"], "mean_peak_error_K": scores["mean_peak_error_K"],
    }


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_maps(output, xyz, truth, predictions, time_s=1.5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("FEM reference", truth)] + list(predictions.items())
    fig, axes = plt.subplots(2, len(panels), figsize=(3.0 * len(panels), 5.1),
                             layout="constrained", squeeze=False, sharex=True, sharey=True)
    top = np.isclose(xyz[:, 2], 6)
    ymax = 10
    temperature_max = np.ceil(float(truth[top].max()) / 100) * 100
    error_max = 1000
    for j, (name, field) in enumerate(panels):
        a = axes[0, j]
        temp = a.scatter(*xyz[top, :2].T, c=field[top], s=3, cmap="inferno", vmin=300, vmax=temperature_max)
        a.set_title(name)
        b = axes[1, j]
        err = b.scatter(*xyz[top, :2].T, c=np.abs(field[top] - truth[top]), s=3, cmap="magma",
                        vmin=0, vmax=error_max)
        b.set_xlabel("x (mm)")
        for ax in (a, b):
            ax.set_xlim(0, 40)
            ax.set_ylim(0, ymax)
            ax.set_aspect("equal")
    axes[0, 0].set_ylabel("y (mm)")
    axes[1, 0].set_ylabel("y (mm)")
    fig.colorbar(temp, ax=axes[0], label="Temperature (K)", shrink=.8, extend="max")
    fig.colorbar(err, ax=axes[1], label="Absolute error (K)", shrink=.8, extend="max")
    fig.suptitle(f"Top surface at held-out time {time_s:.1f} s")
    time_label = f"{time_s:.1f}".replace(".", "p")
    fig.savefig(output / f"top_surface_{time_label}s.png", dpi=170)
    plt.close(fig)


def save_learning_curves(output, histories):
    if not histories:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for name, rows in histories.items():
        evaluated = [row for row in rows if "val_RMSE_K" in row]
        for ax, key in zip(axes, ("val_RMSE_K", "val_heated_RMSE_K")):
            ax.plot([r["epoch"] for r in evaluated], [r[key] for r in evaluated], marker="o", label=name)
    for ax, title in zip(axes, ("All validation nodes", "Validation nodes at ≥1,000 K")):
        ax.set(title=title, xlabel="Epoch", ylabel="RMSE (K)")
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(output / "learning_curves.png", dpi=170)
    plt.close(fig)


def save_hotspot_map(output, xyz, reference, predictions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    indices = (np.isclose(xyz[:, 2], 6) & (xyz[:, 0] >= 13) & (xyz[:, 0] <= 24)
               & (xyz[:, 1] >= 1.5) & (xyz[:, 1] <= 8.5))
    coords = xyz[indices, :2]
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 3.55), sharex=True, sharey=True,
                             layout="constrained")
    panels = {"FEM reference": reference, **predictions}
    for j, (name, field) in enumerate(panels.items()):
        temp = axes[0, j].scatter(*coords.T, c=field[indices], s=5, cmap="inferno", vmin=300, vmax=3000)
        err = axes[1, j].scatter(*coords.T, c=np.abs(field[indices] - reference[indices]),
                                 s=5, cmap="magma", vmin=0, vmax=1000)
        axes[0, j].set_title(name, fontsize=10)
        axes[1, j].set_xlabel("x (mm)")
        for ax in axes[:, j]:
            ax.set(xlim=(13, 24), ylim=(1.5, 8.5), aspect="equal")
            ax.set_xticks([15, 20])
            ax.set_yticks([2, 5, 8])
    axes[0, 0].set_ylabel("y (mm)")
    axes[1, 0].set_ylabel("y (mm)")
    fig.colorbar(temp, ax=axes[0], label="Temperature (K)", extend="max")
    fig.colorbar(err, ax=axes[1], label="Absolute error (K)", extend="max")
    fig.savefig(output / "hotspot_1p5s.png", dpi=210)
    plt.close(fig)
