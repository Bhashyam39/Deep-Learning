"""Mean, ridge, and fixed-weight graph predictors."""
import numpy as np

from data_processing import inverse_scale


def ridge_fit(x, y):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    center = x.mean(axis=0)
    xc = x - center
    gram = xc.T @ xc
    cross = xc.T @ (y - y.mean())
    for alpha in (0.0001, 0.01, 1, 100, 10000):
        coefficient = np.linalg.solve(gram + alpha * np.eye(x.shape[1]), cross)
        intercept = float(y.mean() - center @ coefficient)
        yield alpha, coefficient, intercept


def predict_mean(frames, mean_K):
    return {i: np.full(len(frame), mean_K) for i, frame in frames.items()}


def predict_ridge(frames, coefficients, intercept):
    return {i: frame @ coefficients + intercept for i, frame in frames.items()}


def predict_graph_idw(context, scaling):
    return {i: inverse_scale((edges[:, :, 4] * weights).sum(axis=1), scaling)
            for i, (edges, weights) in context.items()}
