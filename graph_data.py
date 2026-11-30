"""Build leak-free graph inputs from sampled training snapshots."""
import numpy as np
from scipy.spatial import cKDTree

from data_processing import TRAIN
from models.pinn import PHYSICS


K = 4


class GraphContext:
    """Incoming edges from the closest labeled time on each side of a query."""

    def __init__(self, xyz, temperatures, selected, scaling):
        self.xyz = xyz
        self.selected = selected
        self.temperature = {
            i: (temperatures[i, idx] - scaling[0]) / scaling[1]
            for i, idx in selected.items()
        }
        self.trees = {i: cKDTree(xyz[idx]) for i, idx in selected.items()}

    def inputs(self, i, nodes):
        xyz = self.xyz[nodes]
        lo = max((j for j in TRAIN if j < i), default=None)
        hi = min((j for j in TRAIN if j > i), default=None)
        edges = np.zeros((len(nodes), 2 * K, 5), np.float32)
        weights = np.zeros((len(nodes), 2 * K), np.float32)
        for slot, j in enumerate((lo, hi)):
            if j is None:
                continue
            dt = (j - i) / 10
            speed_mm_s = PHYSICS["speed_m_s"] * 1000
            aligned = xyz.copy()
            aligned[:, 0] += speed_mm_s * dt
            distances, neighbors = self.trees[j].query(aligned, k=K)
            delta = self.xyz[self.selected[j][neighbors]] - aligned[:, None, :]
            temporal = 1.0 if lo is None or hi is None else 1 - abs(j - i) / (hi - lo)
            spatial = 1 / (distances**2 + 0.25**2)
            slots = slice(slot * K, (slot + 1) * K)
            weights[:, slots] = temporal * spatial / spatial.sum(axis=1, keepdims=True)
            edges[:, slots, :3] = delta / 1.5
            edges[:, slots, 3] = dt / 0.1
            edges[:, slots, 4] = self.temperature[j][neighbors]
        return edges, weights


def graph_inputs(graph, ids, selected=None):
    if selected is None:
        nodes = np.arange(len(graph.xyz))
        return {i: graph.inputs(i, nodes) for i in ids}
    pairs = [graph.inputs(i, selected[i]) for i in ids]
    return tuple(np.concatenate(parts) for parts in zip(*pairs))
