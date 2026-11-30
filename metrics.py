"""Temperature field and heated-node scoring, including peak errors."""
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
